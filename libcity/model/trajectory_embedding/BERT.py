import torch.nn as nn
import torch
import os
import math
import torch.nn.functional as F
import numpy as np
import copy
import random
from logging import getLogger

try:
    from sentence_transformers import SentenceTransformer
    _SBERT_AVAILABLE = True
except (ImportError, ValueError, ModuleNotFoundError, Exception):
    _SBERT_AVAILABLE = False
    SentenceTransformer = None


def drop_path_func(x, drop_prob=0., training=False):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks).
    """
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks).
    """
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path_func(x, self.drop_prob, self.training)


class PositionalEmbedding(nn.Module):

    def __init__(self, d_model, max_len=512):
        super().__init__()
        self.d_model = d_model
        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()

        pe[:, 0::2] = torch.sin(position * div_term)  # (max_len, d_model/2)
        pe[:, 1::2] = torch.cos(position * div_term)  # (max_len, d_model/2)

        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x, position_ids=None):
        """

        Args:
            x: (B, T, d_model)
            position_ids: (B, T) or None

        Returns:
            (1, T, d_model) / (B, T, d_model)

        """
        if position_ids is None:
            return self.pe[:, :x.size(1)].detach()
        else:
            batch_size, seq_len = position_ids.shape
            pe = self.pe[:, :seq_len, :]  # (1, T, d_model)
            pe = pe.expand((position_ids.shape[0], -1, -1))  # (B, T, d_model)
            pe = pe.reshape(-1, self.d_model)  # (B * T, d_model)
            position_ids = position_ids.reshape(-1, 1).squeeze(1)  # (B * T,)
            output_pe = pe[position_ids].reshape(batch_size, seq_len, self.d_model).detach()
            return output_pe


class GATLayer(torch.nn.Module):
    """
    Base class for all implementations as there is much code that would otherwise be copy/pasted.

    """

    head_dim = 1

    def __init__(self, num_in_features, num_out_features, num_of_heads, concat=True, activation=nn.ELU(),
                 dropout_prob=0.6, add_skip_connection=True, bias=True, load_trans_prob=True):

        super().__init__()

        # Saving these as we'll need them in forward propagation in children layers (imp1/2/3)
        self.num_of_heads = num_of_heads
        self.num_out_features = num_out_features
        self.concat = concat  # whether we should concatenate or average the attention heads
        self.add_skip_connection = add_skip_connection
        self.load_trans_prob = load_trans_prob

        #
        # Trainable weights: linear projection matrix (denoted as "W" in the paper), attention target/source
        # (denoted as "a" in the paper) and bias (not mentioned in the paper but present in the official GAT repo)
        #
        # You can treat this one matrix as num_of_heads independent W matrices
        self.linear_proj = nn.Linear(num_in_features, num_of_heads * num_out_features, bias=False)
        if self.load_trans_prob:
            self.linear_proj_tran_prob = nn.Linear(1, num_of_heads * num_out_features, bias=False)

        # After we concatenate target node (node i) and source node (node j) we apply the additive scoring function
        # which gives us un-normalized score "e". Here we split the "a" vector - but the semantics remain the same.

        # Basically instead of doing [x, y] (concatenation, x/y are node feature vectors) and dot product with "a"
        # we instead do a dot product between x and "a_left" and y and "a_right" and we sum them up
        self.scoring_fn_target = nn.Parameter(torch.Tensor(1, num_of_heads, num_out_features))
        self.scoring_fn_source = nn.Parameter(torch.Tensor(1, num_of_heads, num_out_features))
        if self.load_trans_prob:
            self.scoring_trans_prob = nn.Parameter(torch.Tensor(1, num_of_heads, num_out_features))

        # Bias is definitely not crucial to GAT - feel free to experiment (I pinged the main author, Petar, on this one)
        if bias and concat:
            self.bias = nn.Parameter(torch.Tensor(num_of_heads * num_out_features))
        elif bias and not concat:
            self.bias = nn.Parameter(torch.Tensor(num_out_features))
        else:
            self.register_parameter('bias', None)

        if add_skip_connection:
            self.skip_proj = nn.Linear(num_in_features, num_of_heads * num_out_features, bias=False)
        else:
            self.register_parameter('skip_proj', None)

        #
        # End of trainable weights
        #
        self.leakyReLU = nn.LeakyReLU(0.2)  # using 0.2 as in the paper, no need to expose every setting
        self.softmax = nn.Softmax(dim=-1)  # -1 stands for apply the log-softmax along the last dimension
        self.activation = activation
        # Probably not the nicest design but I use the same module in 3 locations, before/after features projection
        # and for attention coefficients. Functionality-wise it's the same as using independent modules.
        self.dropout = nn.Dropout(p=dropout_prob)

        self.init_params()

    def init_params(self):
        """
        The reason we're using Glorot (aka Xavier uniform) initialization is because it's a default TF initialization:
            https://stackoverflow.com/questions/37350131/what-is-the-default-variable-initializer-in-tensorflow

        The original repo was developed in TensorFlow (TF) and they used the default initialization.
        Feel free to experiment - there may be better initializations depending on your problem.

        """
        nn.init.xavier_uniform_(self.linear_proj.weight)
        nn.init.xavier_uniform_(self.scoring_fn_target)
        nn.init.xavier_uniform_(self.scoring_fn_source)
        if self.load_trans_prob:
            nn.init.xavier_uniform_(self.linear_proj_tran_prob.weight)
            nn.init.xavier_uniform_(self.scoring_trans_prob)

        if self.bias is not None:
            torch.nn.init.zeros_(self.bias)

    def skip_concat_bias(self, in_nodes_features, out_nodes_features):

        # if the tensor is not contiguously stored in memory we'll get an error after we try to do certain ops like view
        # only imp1 will enter this one
        if not out_nodes_features.is_contiguous():
            out_nodes_features = out_nodes_features.contiguous()

        if self.add_skip_connection:  # add skip or residual connection
            if out_nodes_features.shape[-1] == in_nodes_features.shape[-1]:  # if FIN == FOUT
                # unsqueeze does this: (N, FIN) -> (N, 1, FIN), out features are (N, NH, FOUT) so 1 gets broadcast to NH
                # thus we're basically copying input vectors NH times and adding to processed vectors
                out_nodes_features += in_nodes_features.unsqueeze(1)
            else:
                # FIN != FOUT so we need to project input feature vectors into dimension that can be added to output
                # feature vectors. skip_proj adds lots of additional capacity which may cause overfitting.
                out_nodes_features += self.skip_proj(in_nodes_features).view(-1, self.num_of_heads, self.num_out_features)

        if self.concat:
            # shape = (N, NH, FOUT) -> (N, NH*FOUT)
            out_nodes_features = out_nodes_features.view(-1, self.num_of_heads * self.num_out_features)
        else:
            # shape = (N, NH, FOUT) -> (N, FOUT)
            out_nodes_features = out_nodes_features.mean(dim=self.head_dim)

        if self.bias is not None:
            out_nodes_features += self.bias

        return out_nodes_features if self.activation is None else self.activation(out_nodes_features)


class GATLayerImp3(GATLayer):
    """
    Implementation #3 was inspired by PyTorch Geometric: https://github.com/rusty1s/pytorch_geometric

    But, it's hopefully much more readable! (and of similar performance)

    It's suitable for both transductive and inductive settings. In the inductive setting we just merge the graphs
    into a single graph with multiple components and this layer is agnostic to that fact! <3

    """

    src_nodes_dim = 0  # position of source nodes in edge index
    trg_nodes_dim = 1  # position of target nodes in edge index

    nodes_dim = 0      # node dimension/axis
    head_dim = 1       # attention head dimension/axis

    def __init__(self, num_in_features, num_out_features, num_of_heads, concat=True, activation=nn.ELU(),
                 dropout_prob=0.6, add_skip_connection=True, bias=True, load_trans_prob=True):

        # Delegate initialization to the base class
        super().__init__(num_in_features, num_out_features, num_of_heads, concat, activation, dropout_prob,
                         add_skip_connection, bias, load_trans_prob)

    def forward(self, data):
        #
        # Step 1: Linear Projection + regularization
        #
        in_nodes_features, edge_index, edge_prob = data  # unpack data edge_prob=(E, 1)
        num_of_nodes = in_nodes_features.shape[self.nodes_dim]
        assert edge_index.shape[0] == 2, f'Expected edge index with shape=(2,E) got {edge_index.shape}'

        # shape = (N, FIN) where N - number of nodes in the graph, FIN - number of input features per node
        # We apply the dropout to all of the input node features (as mentioned in the paper)
        # Note: for Cora features are already super sparse so it's questionable how much this actually helps
        in_nodes_features = self.dropout(in_nodes_features)

        # shape = (N, FIN) * (FIN, NH*FOUT) -> (N, NH, FOUT) where NH - number of heads, FOUT - num of output features
        # We project the input node features into NH independent output features (one for each attention head)
        nodes_features_proj = self.linear_proj(in_nodes_features).view(-1, self.num_of_heads, self.num_out_features)
        nodes_features_proj = self.dropout(nodes_features_proj)  # in the official GAT imp they did dropout here as well

        if self.load_trans_prob:
            # shape = (E, 1) * (1, NH*FOUT) -> (E, NH, FOUT) where NH - number of heads, FOUT - num of output features
            trans_prob_proj = self.linear_proj_tran_prob(edge_prob).view(
                -1, self.num_of_heads, self.num_out_features)  # (E, NH, FOUT)
            trans_prob_proj = self.dropout(trans_prob_proj)
        #
        # Step 2: Edge attention calculation
        #

        # Apply the scoring function (* represents element-wise (a.k.a. Hadamard) product)
        # shape = (N, NH, FOUT) * (1, NH, FOUT) -> (N, NH, FOUT) -> (N, NH) because sum squeezes the last dimension
        # Optimization note: torch.sum() is as performant as .sum() in my experiments
        scores_source = (nodes_features_proj * self.scoring_fn_source).sum(dim=-1)
        scores_target = (nodes_features_proj * self.scoring_fn_target).sum(dim=-1)

        # We simply copy (lift) the scores for source/target nodes based on the edge index. Instead of preparing all
        # the possible combinations of scores we just prepare those that will actually be used and those are defined
        # by the edge index.
        # scores shape = (E, NH), nodes_features_proj_lifted shape = (E, NH, FOUT), E - number of edges in the graph
        scores_source_lifted, scores_target_lifted, nodes_features_proj_lifted = self.lift(
            scores_source, scores_target, nodes_features_proj, edge_index)
        if self.load_trans_prob:
            # shape = (E, NH, FOUT) * (1, NH, FOUT) -> (E, NH, FOUT) -> (E, NH)
            scores_trans_prob = (trans_prob_proj * self.scoring_trans_prob).sum(dim=-1)  # (E, NH)
            scores_per_edge = self.leakyReLU(scores_source_lifted + scores_target_lifted + scores_trans_prob)
        else:
            scores_per_edge = self.leakyReLU(scores_source_lifted + scores_target_lifted)

        # shape = (E, NH, 1)
        attentions_per_edge = self.neighborhood_aware_softmax(scores_per_edge, edge_index[self.trg_nodes_dim], num_of_nodes)
        # Add stochasticity to neighborhood aggregation
        attentions_per_edge = self.dropout(attentions_per_edge)

        #
        # Step 3: Neighborhood aggregation
        #

        # Element-wise (aka Hadamard) product. Operator * does the same thing as torch.mul
        # shape = (E, NH, FOUT) * (E, NH, 1) -> (E, NH, FOUT), 1 gets broadcast into FOUT
        nodes_features_proj_lifted_weighted = nodes_features_proj_lifted * attentions_per_edge

        # This part sums up weighted and projected neighborhood feature vectors for every target node
        # shape = (N, NH, FOUT)
        out_nodes_features = self.aggregate_neighbors(nodes_features_proj_lifted_weighted, edge_index, in_nodes_features, num_of_nodes)

        #
        # Step 4: Residual/skip connections, concat and bias
        #
        out_nodes_features = self.skip_concat_bias(in_nodes_features, out_nodes_features)
        return (out_nodes_features, edge_index, edge_prob)

    #
    # Helper functions (without comments there is very little code so don't be scared!)
    #

    def neighborhood_aware_softmax(self, scores_per_edge, trg_index, num_of_nodes):
        """
        As the fn name suggest it does softmax over the neighborhoods. Example: say we have 5 nodes in a graph.
        Two of them 1, 2 are connected to node 3. If we want to calculate the representation for node 3 we should take
        into account feature vectors of 1, 2 and 3 itself. Since we have scores for edges 1-3, 2-3 and 3-3
        in scores_per_edge variable, this function will calculate attention scores like this: 1-3/(1-3+2-3+3-3)
        (where 1-3 is overloaded notation it represents the edge 1-3 and it's (exp) score) and similarly for 2-3 and 3-3
         i.e. for this neighborhood we don't care about other edge scores that include nodes 4 and 5.

        Note:
        Subtracting the max value from logits doesn't change the end result but it improves the numerical stability
        and it's a fairly common "trick" used in pretty much every deep learning libcity.
        Check out this link for more details:

        https://stats.stackexchange.com/questions/338285/how-does-the-subtraction-of-the-logit-maximum-improve-learning

        """
        # Calculate the numerator. Make logits <= 0 so that e^logit <= 1 (this will improve the numerical stability)
        scores_per_edge = scores_per_edge - scores_per_edge.max()  # (E, NH)
        exp_scores_per_edge = scores_per_edge.exp()  # softmax, (E, NH)

        # Calculate the denominator. shape = (E, NH)
        neigborhood_aware_denominator = self.sum_edge_scores_neighborhood_aware(exp_scores_per_edge, trg_index, num_of_nodes)

        # 1e-16 is theoretically not needed but is only there for numerical stability (avoid div by 0) - due to the
        # possibility of the computer rounding a very small number all the way to 0.
        attentions_per_edge = exp_scores_per_edge / (neigborhood_aware_denominator + 1e-16)

        # shape = (E, NH) -> (E, NH, 1) so that we can do element-wise multiplication with projected node features
        return attentions_per_edge.unsqueeze(-1)

    def sum_edge_scores_neighborhood_aware(self, exp_scores_per_edge, trg_index, num_of_nodes):
        # The shape must be the same as in exp_scores_per_edge (required by scatter_add_) i.e. from E -> (E, NH)
        trg_index_broadcasted = self.explicit_broadcast(trg_index, exp_scores_per_edge)

        # shape = (N, NH), where N is the number of nodes and NH the number of attention heads
        size = list(exp_scores_per_edge.shape)  # convert to list otherwise assignment is not possible
        size[self.nodes_dim] = num_of_nodes
        neighborhood_sums = torch.zeros(size, dtype=exp_scores_per_edge.dtype, device=exp_scores_per_edge.device)

        # position i will contain a sum of exp scores of all the nodes that point to the node i (as dictated by the
        # target index)
        neighborhood_sums.scatter_add_(self.nodes_dim, trg_index_broadcasted, exp_scores_per_edge)

        # Expand again so that we can use it as a softmax denominator. e.g. node i's sum will be copied to
        # all the locations where the source nodes pointed to i (as dictated by the target index)
        # shape = (N, NH) -> (E, NH)
        return neighborhood_sums.index_select(self.nodes_dim, trg_index)

    def aggregate_neighbors(self, nodes_features_proj_lifted_weighted, edge_index, in_nodes_features, num_of_nodes):
        size = list(nodes_features_proj_lifted_weighted.shape)  # convert to list otherwise assignment is not possible
        size[self.nodes_dim] = num_of_nodes  # shape = (N, NH, FOUT)
        out_nodes_features = torch.zeros(size, dtype=in_nodes_features.dtype, device=in_nodes_features.device)

        # shape = (E) -> (E, NH, FOUT)
        trg_index_broadcasted = self.explicit_broadcast(edge_index[self.trg_nodes_dim], nodes_features_proj_lifted_weighted)
        # aggregation step - we accumulate projected, weighted node features for all the attention heads
        # shape = (E, NH, FOUT) -> (N, NH, FOUT)
        out_nodes_features.scatter_add_(self.nodes_dim, trg_index_broadcasted, nodes_features_proj_lifted_weighted)

        return out_nodes_features

    def lift(self, scores_source, scores_target, nodes_features_matrix_proj, edge_index):
        """
        Lifts i.e. duplicates certain vectors depending on the edge index.
        One of the tensor dims goes from N -> E (that's where the "lift" comes from).

        """
        src_nodes_index = edge_index[self.src_nodes_dim]
        trg_nodes_index = edge_index[self.trg_nodes_dim]

        # Using index_select is faster than "normal" indexing (scores_source[src_nodes_index]) in PyTorch!
        scores_source = scores_source.index_select(self.nodes_dim, src_nodes_index)
        scores_target = scores_target.index_select(self.nodes_dim, trg_nodes_index)
        nodes_features_matrix_proj_lifted = nodes_features_matrix_proj.index_select(self.nodes_dim, src_nodes_index)

        return scores_source, scores_target, nodes_features_matrix_proj_lifted

    def explicit_broadcast(self, this, other):
        # E -> (E, NH)
        # Append singleton dimensions until this.dim() == other.dim()
        for _ in range(this.dim(), other.dim()):
            this = this.unsqueeze(-1)

        # Explicitly expand so that shapes are the same
        return this.expand_as(other)


class GAT(nn.Module):

    def __init__(self, d_model, in_feature, num_heads_per_layer, num_features_per_layer,
                 add_skip_connection=True, bias=True, dropout=0.6, load_trans_prob=True, avg_last=True):
        super().__init__()
        self.d_model = d_model
        assert len(num_heads_per_layer) == len(num_features_per_layer), f'Enter valid arch params.'

        num_features_per_layer = [in_feature] + num_features_per_layer
        num_heads_per_layer = [1] + num_heads_per_layer  # trick - so that I can nicely create GAT layers below
        if avg_last:
            assert num_features_per_layer[-1] == d_model
        else:
            assert num_features_per_layer[-1] * num_heads_per_layer[-1] == d_model
        num_of_layers = len(num_heads_per_layer) - 1

        gat_layers = []  # collect GAT layers
        for i in range(num_of_layers):
            if i == num_of_layers - 1:
                if avg_last:
                    concat_input = False
                else:
                    concat_input = True
            else:
                concat_input = True
            layer = GATLayerImp3(
                num_in_features=num_features_per_layer[i] * num_heads_per_layer[i],  # consequence of concatenation
                num_out_features=num_features_per_layer[i+1],
                num_of_heads=num_heads_per_layer[i+1],
                concat=concat_input,  # last GAT layer does mean avg, the others do concat
                activation=nn.ELU() if i < num_of_layers - 1 else None,  # last layer just outputs raw scores
                dropout_prob=dropout,
                add_skip_connection=add_skip_connection,
                bias=bias,
                load_trans_prob=load_trans_prob
            )
            gat_layers.append(layer)

        self.gat_net = nn.Sequential(
            *gat_layers,
        )

    def forward(self, node_features, edge_index_input, edge_prob_input, x):
        """

        Args:
            node_features: (vocab_size, fea_dim)
            edge_index_input: (2, E)
            edge_prob_input: (E, 1)
            x: (B, T) road IDs to look up

        Returns:
            (B, T, d_model)

        """
        data = (node_features, edge_index_input, edge_prob_input)
        (node_fea_emb, edge_index, edge_prob) = self.gat_net(data)  # (V, d_model)
        # Old impl built a (B, V, D) intermediate via expand+reshape, costing
        # B*V*D*4 bytes (e.g. 256*35964*256*4 ≈ 9.4 GB on BJ). Direct gather
        # avoids materializing it: just index into the shared (V, D) table.
        return node_fea_emb[x]  # (B, T, d_model)


class BERTEmbedding(nn.Module):

    def __init__(self, d_model, dropout=0.1, add_time_in_day=False, add_day_in_week=False,
                 add_pe=True, node_fea_dim=10, add_gat=True, road_encoder='gat',
                 gat_heads_per_layer=None, gat_features_per_layer=None, gat_dropout=0.6,
                 load_trans_prob=True, avg_last=True, vocab_size=None):
        """

        Args:
            vocab_size: total vocab size
            d_model: embedding size of token embedding
            dropout: dropout rate
        """
        super().__init__()
        self.add_time_in_day = add_time_in_day
        self.add_day_in_week = add_day_in_week
        self.add_pe = add_pe
        self.add_gat = add_gat
        self.road_encoder = road_encoder

        if road_encoder == 'id':
            # Road-ID ablation: city-specific lookup table. Unseen target roads
            # map to <unk> (index 1) via the dataset's loc2index fallback.
            self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        elif road_encoder == 'mlp':
            # Feature-MLP ablation: consume the city-agnostic 45D static road
            # schema through a plain MLP (no topology / edge aggregation), then
            # gather by the trajectory's road IDs exactly like the GAT path.
            self.token_embedding = nn.Sequential(
                nn.Linear(node_fea_dim, d_model),
                nn.ReLU(),
                nn.Linear(d_model, d_model),
            )
        else:
            self.token_embedding = GAT(d_model=d_model, in_feature=node_fea_dim,
                                   num_heads_per_layer=gat_heads_per_layer,
                                   num_features_per_layer=gat_features_per_layer,
                                   add_skip_connection=True, bias=True, dropout=gat_dropout,
                                   load_trans_prob=load_trans_prob, avg_last=avg_last)
        if self.add_pe:
            self.position_embedding = PositionalEmbedding(d_model=d_model)
        if self.add_time_in_day:
            self.daytime_embedding = nn.Embedding(1441, d_model, padding_idx=0)
        if self.add_day_in_week:
            self.weekday_embedding = nn.Embedding(8, d_model, padding_idx=0)
        self.dropout = nn.Dropout(p=dropout)
        self.d_model = d_model

    def forward(self, sequence, position_ids=None, graph_dict=None):
        """

        Args:
            sequence: (B, T, F) [loc, ts, mins, weeks, usr]
            position_ids: (B, T) or None
            graph_dict(dict): including:
                in_lap_mx: (vocab_size, lap_dim)
                out_lap_mx: (vocab_size, lap_dim)
                indegree: (vocab_size, )
                outdegree: (vocab_size, )

        Returns:
            (B, T, d_model)

        """
        if self.road_encoder == 'id':
            x = self.token_embedding(sequence[:, :, 0].long())
        elif self.road_encoder == 'mlp':
            x = self.token_embedding(graph_dict['node_features'])[sequence[:, :, 0]]
        else:
            x = self.token_embedding(node_features=graph_dict['node_features'],
                                         edge_index_input=graph_dict['edge_index'],
                                         edge_prob_input=graph_dict['loc_trans_prob'],
                                         x=sequence[:, :, 0])  # (B, T, d_model)
        if self.add_pe:
            x += self.position_embedding(x, position_ids)  # (B, T, d_model)
        if self.add_time_in_day:
            x += self.daytime_embedding(sequence[:, :, 2])  # (B, T, d_model)
        if self.add_day_in_week:
            x += self.weekday_embedding(sequence[:, :, 3])  # (B, T, d_model)
        return self.dropout(x)


class MultiHeadedAttention(nn.Module):

    def __init__(self, num_heads, d_model, dim_out, attn_drop=0., proj_drop=0.,
                 add_cls=True, device=torch.device('cpu'), add_temporal_bias=True,
                 temporal_bias_dim=64, use_mins_interval=False):
        super().__init__()
        assert d_model % num_heads == 0

        # We assume d_v always equals d_k
        self.d_k = d_model // num_heads
        self.num_heads = num_heads
        self.device = device
        self.add_cls = add_cls
        self.scale = self.d_k ** -0.5  # 1/sqrt(dk)
        self.add_temporal_bias = add_temporal_bias
        self.temporal_bias_dim = temporal_bias_dim
        self.use_mins_interval = use_mins_interval

        self.linear_layers = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(3)])
        self.dropout = nn.Dropout(p=attn_drop)

        self.proj = nn.Linear(d_model, dim_out)
        self.proj_drop = nn.Dropout(proj_drop)

        if self.add_temporal_bias:
            if self.temporal_bias_dim != 0 and self.temporal_bias_dim != -1:
                self.temporal_mat_bias_1 = nn.Linear(1, self.temporal_bias_dim, bias=True)
                self.temporal_mat_bias_2 = nn.Linear(self.temporal_bias_dim, 1, bias=True)
            elif self.temporal_bias_dim == -1:
                self.temporal_mat_bias = nn.Parameter(torch.Tensor(1, 1))
                nn.init.xavier_uniform_(self.temporal_mat_bias)

    def forward(self, x, padding_masks, future_mask=True, output_attentions=False, batch_temporal_mat=None):
        """

        Args:
            x: (B, T, d_model)
            padding_masks: (B, 1, T, T) padding_mask
            future_mask: True/False
            batch_temporal_mat: (B, T, T)

        Returns:

        """
        batch_size, seq_len, d_model = x.shape

        # 1) Do all the linear projections in batch from d_model => h x d_k
        # l(x) --> (B, T, d_model)
        # l(x).view() --> (B, T, head, d_k)
        query, key, value = [l(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
                             for l, x in zip(self.linear_layers, (x, x, x))]
        # q, k, v --> (B, head, T, d_k)

        # 2) Apply attention on all the projected vectors in batch.
        scores = torch.matmul(query, key.transpose(-2, -1)) * self.scale  # (B, head, T, T)

        if self.add_temporal_bias:
            if self.use_mins_interval:
                batch_temporal_mat = 1.0 / torch.log(
                    torch.exp(torch.tensor(1.0).to(self.device)) +
                    (batch_temporal_mat / torch.tensor(60.0).to(self.device)))
            else:
                batch_temporal_mat = 1.0 / torch.log(
                    torch.exp(torch.tensor(1.0).to(self.device)) + batch_temporal_mat)
            if self.temporal_bias_dim != 0 and self.temporal_bias_dim != -1:
                batch_temporal_mat = self.temporal_mat_bias_2(F.leaky_relu(
                    self.temporal_mat_bias_1(batch_temporal_mat.unsqueeze(-1)),
                    negative_slope=0.2)).squeeze(-1)  # (B, T, T)
            if self.temporal_bias_dim == -1:
                batch_temporal_mat = batch_temporal_mat * self.temporal_mat_bias.expand((1, seq_len, seq_len))
            batch_temporal_mat = batch_temporal_mat.unsqueeze(1)  # (B, 1, T, T)
            scores += batch_temporal_mat  # (B, 1, T, T)

        if padding_masks is not None:
            scores.masked_fill_(padding_masks == 0, float('-inf'))

        if future_mask:
            mask_postion = torch.triu(torch.ones((1, seq_len, seq_len)), diagonal=1).bool().to(self.device)
            if self.add_cls:
                mask_postion[:, 0, :] = 0
            scores.masked_fill_(mask_postion, float('-inf'))

        p_attn = F.softmax(scores, dim=-1)  # (B, head, T, T)
        p_attn = self.dropout(p_attn)
        out = torch.matmul(p_attn, value)  # (B, head, T, d_k)

        # 3) "Concat" using a view and apply a final linear.
        out = out.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.d_k)  # (B, T, d_model)
        out = self.proj(out)  # (B, T, N, D)
        out = self.proj_drop(out)
        if output_attentions:
            return out, p_attn  # (B, T, dim_out), (B, head, T, T)
        else:
            return out, None  # (B, T, dim_out)


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.1):
        """Position-wise Feed-Forward Networks
        Args:
            in_features:
            hidden_features:
            out_features:
            act_layer:
            drop:
        """
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class TransformerBlock(nn.Module):
    """
    Bidirectional Encoder = Transformer (self-attention)
    Transformer = MultiHead_Attention + Feed_Forward with sublayer connection
    """

    def __init__(self, d_model, attn_heads, feed_forward_hidden, drop_path,
                 attn_drop, dropout, type_ln='pre', add_cls=True,
                 device=torch.device('cpu'), add_temporal_bias=True,
                 temporal_bias_dim=64, use_mins_interval=False):
        """

        Args:
            d_model: hidden size of transformer
            attn_heads: head sizes of multi-head attention
            feed_forward_hidden: feed_forward_hidden, usually 4*d_model
            drop_path: encoder dropout rate
            attn_drop: attn dropout rate
            dropout: dropout rate
            type_ln:
        """

        super().__init__()
        self.attention = MultiHeadedAttention(num_heads=attn_heads, d_model=d_model, dim_out=d_model,
                                              attn_drop=attn_drop, proj_drop=dropout, add_cls=add_cls,
                                              device=device, add_temporal_bias=add_temporal_bias,
                                              temporal_bias_dim=temporal_bias_dim,
                                              use_mins_interval=use_mins_interval)
        self.mlp = Mlp(in_features=d_model, hidden_features=feed_forward_hidden,
                       out_features=d_model, act_layer=nn.GELU, drop=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.type_ln = type_ln

    def forward(self, x, padding_masks, future_mask=True, output_attentions=False, batch_temporal_mat=None):
        """

        Args:
            x: (B, T, d_model)
            padding_masks: (B, 1, T, T)
            future_mask: True/False
            batch_temporal_mat: (B, T, T)

        Returns:
            (B, T, d_model)

        """
        if self.type_ln == 'pre':
            attn_out, attn_score = self.attention(self.norm1(x), padding_masks=padding_masks,
                                                  future_mask=future_mask, output_attentions=output_attentions,
                                                  batch_temporal_mat=batch_temporal_mat)
            x = x + self.drop_path(attn_out)
            x = x + self.drop_path(self.mlp(self.norm2(x)))
        elif self.type_ln == 'post':
            attn_out, attn_score = self.attention(x, padding_masks=padding_masks,
                                                  future_mask=future_mask, output_attentions=output_attentions,
                                                  batch_temporal_mat=batch_temporal_mat)
            x = self.norm1(x + self.drop_path(attn_out))
            x = self.norm2(x + self.drop_path(self.mlp(x)))
        else:
            raise ValueError('Error type_ln {}'.format(self.type_ln))
        return x, attn_score


class BERT(nn.Module):
    """
    BERT model : Bidirectional Encoder Representations from Transformers.
    """

    def __init__(self, config, data_feature):
        """
        Args:
        """
        super().__init__()

        self.config = config

        self.vocab_size = data_feature.get('vocab_size')
        self.usr_num = data_feature.get('usr_num')
        self.node_fea_dim = data_feature.get('node_fea_dim')

        self.d_model = self.config.get('d_model', 768)
        self.n_layers = self.config.get('n_layers', 12)
        self.attn_heads = self.config.get('attn_heads', 12)
        self.mlp_ratio = self.config.get('mlp_ratio', 4)
        self.dropout = self.config.get('dropout', 0.1)
        self.drop_path = self.config.get('drop_path', 0.3)
        self.lape_dim = self.config.get('lape_dim', 256)
        self.attn_drop = self.config.get('attn_drop', 0.1)
        self.type_ln = self.config.get('type_ln', 'pre')
        self.future_mask = self.config.get('future_mask', False)
        self.add_cls = self.config.get('add_cls', False)
        self.device = self.config.get('device', torch.device('cpu'))
        self.cutoff_row_rate = self.config.get('cutoff_row_rate', 0.2)
        self.cutoff_column_rate = self.config.get('cutoff_column_rate', 0.2)
        self.cutoff_random_rate = self.config.get('cutoff_random_rate', 0.2)
        self.sample_rate = self.config.get('sample_rate', 0.2)
        self.device = self.config.get('device', torch.device('cpu'))
        self.add_time_in_day = self.config.get('add_time_in_day', True)
        self.add_day_in_week = self.config.get('add_day_in_week', True)
        self.add_pe = self.config.get('add_pe', True)
        self.add_gat = self.config.get('add_gat', True)
        self.road_encoder = self.config.get('road_encoder', 'gat')
        self.gat_heads_per_layer = self.config.get('gat_heads_per_layer', [8, 1])
        self.gat_features_per_layer = self.config.get('gat_features_per_layer', [16, self.d_model])
        self.gat_dropout = self.config.get('gat_dropout', 0.6)
        self.gat_avg_last = self.config.get('gat_avg_last', True)
        self.load_trans_prob = self.config.get('load_trans_prob', False)
        self.add_temporal_bias = self.config.get('add_temporal_bias', True)
        self.temporal_bias_dim = self.config.get('temporal_bias_dim', 64)
        self.use_mins_interval = self.config.get('use_mins_interval', False)

        # paper noted they used 4*hidden_size for ff_network_hidden_size
        self.feed_forward_hidden = self.d_model * self.mlp_ratio

        # embedding for BERT, sum of ... embeddings
        self.embedding = BERTEmbedding(d_model=self.d_model, dropout=self.dropout,
                                       add_time_in_day=self.add_time_in_day, add_day_in_week=self.add_day_in_week,
                                       add_pe=self.add_pe, node_fea_dim=self.node_fea_dim, add_gat=self.add_gat,
                                       road_encoder=self.road_encoder,
                                       vocab_size=self.vocab_size,
                                       gat_heads_per_layer=self.gat_heads_per_layer,
                                       gat_features_per_layer=self.gat_features_per_layer, gat_dropout=self.gat_dropout,
                                       load_trans_prob=self.load_trans_prob, avg_last=self.gat_avg_last)

        # multi-layers transformer blocks, deep network
        enc_dpr = [x.item() for x in torch.linspace(0, self.drop_path, self.n_layers)]  # stochastic depth decay rule
        self.transformer_blocks = nn.ModuleList(
            [TransformerBlock(d_model=self.d_model, attn_heads=self.attn_heads,
                              feed_forward_hidden=self.feed_forward_hidden, drop_path=enc_dpr[i],
                              attn_drop=self.attn_drop, dropout=self.dropout,
                              type_ln=self.type_ln, add_cls=self.add_cls,
                              device=self.device, add_temporal_bias=self.add_temporal_bias,
                              temporal_bias_dim=self.temporal_bias_dim,
                              use_mins_interval=self.use_mins_interval) for i in range(self.n_layers)])

    def _shuffle_position_ids(self, x, padding_masks, position_ids):
        batch_size, seq_len, feat_dim = x.shape
        if position_ids is None:
            position_ids = torch.arange(512).expand((batch_size, -1))[:, :seq_len].to(device=self.device)

        # shuffle position_ids
        shuffled_pid = []
        for bsz_id in range(batch_size):
            sample_pid = position_ids[bsz_id]  # (512, )
            sample_mask = padding_masks[bsz_id]  # (seq_length, )
            num_tokens = sample_mask.sum().int().item()
            indexes = list(range(num_tokens))
            random.shuffle(indexes)
            rest_indexes = list(range(num_tokens, seq_len))
            total_indexes = indexes + rest_indexes
            shuffled_pid.append(torch.index_select(sample_pid, 0, torch.tensor(total_indexes).to(
                device=self.device)).unsqueeze(0))
        shuffled_pid = torch.cat(shuffled_pid, 0).to(device=self.device)   # (batch_size, seq_length)
        return shuffled_pid

    def _sample_span(self, x, padding_masks, sample_rate=0.2):
        batch_size, seq_len, feat_dim = x.shape

        if sample_rate > 0:
            true_seq_len = padding_masks.sum(1).cpu().numpy()
            mask = []
            for true_len in true_seq_len:
                sample_len = max(int(true_len * (1 - sample_rate)), 1)
                start_id = np.random.randint(0, high=true_len - sample_len + 1)
                tmp = [1] * seq_len
                for idx in range(start_id, start_id + sample_len):
                    tmp[idx] = 0
                mask.append(tmp)
            mask = torch.ByteTensor(mask).bool().to(self.device)
            x = x.masked_fill(mask.unsqueeze(-1), value=0.)
            padding_masks = padding_masks.masked_fill(mask, value=0)

        return x, padding_masks

    def _cutoff_embeddings(self, embedding_output, padding_masks, direction, cutoff_rate=0.2):
        batch_size, seq_len, d_model = embedding_output.shape
        cutoff_embeddings = []
        for bsz_id in range(batch_size):
            sample_embedding = embedding_output[bsz_id]
            sample_mask = padding_masks[bsz_id]
            if direction == "row":
                num_dimensions = sample_mask.sum().int().item()  # number of tokens
                dim_index = 0
            elif direction == "column":
                num_dimensions = d_model
                dim_index = 1
            elif direction == "random":
                num_dimensions = sample_mask.sum().int().item() * d_model
                dim_index = 0
            else:
                raise ValueError(f"direction should be either row or column, but got {direction}")
            num_cutoff_indexes = int(num_dimensions * cutoff_rate)
            if num_cutoff_indexes < 0 or num_cutoff_indexes > num_dimensions:
                raise ValueError(f"number of cutoff dimensions should be in (0, {num_dimensions}), but got {num_cutoff_indexes}")
            indexes = list(range(num_dimensions))
            random.shuffle(indexes)
            cutoff_indexes = indexes[:num_cutoff_indexes]
            if direction == "random":
                sample_embedding = sample_embedding.reshape(-1)  # (seq_length * d_model, )
            cutoff_embedding = torch.index_fill(sample_embedding, dim_index, torch.tensor(
                cutoff_indexes, dtype=torch.long).to(device=self.device), 0.0)
            if direction == "random":
                cutoff_embedding = cutoff_embedding.reshape(seq_len, d_model)
            cutoff_embeddings.append(cutoff_embedding.unsqueeze(0))
        cutoff_embeddings = torch.cat(cutoff_embeddings, 0).to(device=self.device)  # (batch_size, seq_length, d_model)
        assert cutoff_embeddings.shape == embedding_output.shape
        return cutoff_embeddings

    def _shuffle_embeddings(self, embedding_output, padding_masks):
        batch_size, seq_len, d_model = embedding_output.shape
        shuffled_embeddings = []
        for bsz_id in range(batch_size):
            sample_embedding = embedding_output[bsz_id]  # (seq_length, d_model)
            sample_mask = padding_masks[bsz_id]  # (seq_length, )
            num_tokens = sample_mask.sum().int().item()
            indexes = list(range(num_tokens))
            random.shuffle(indexes)
            rest_indexes = list(range(num_tokens, seq_len))
            total_indexes = indexes + rest_indexes
            shuffled_embeddings.append(torch.index_select(sample_embedding, 0, torch.tensor(total_indexes).to(
                device=self.device)).unsqueeze(0))
        shuffled_embeddings = torch.cat(shuffled_embeddings, 0).to(device=self.device)  # (batch_size, seq_length, d_model)
        return shuffled_embeddings

    def forward(self, x, padding_masks, batch_temporal_mat=None, argument_methods=None, graph_dict=None,
                output_hidden_states=False, output_attentions=False):
        """
        Args:
            x: (batch_size, seq_length, feat_dim) torch tensor of masked features (input)
            padding_masks: (batch_size, seq_length) boolean tensor, 1 means keep vector at this position, 0 means padding
        Returns:
            output: (batch_size, seq_length, feat_dim)
        """
        position_ids = None

        if argument_methods is not None:
            if 'shuffle_position' in argument_methods:
                position_ids = self._shuffle_position_ids(
                    x=x, padding_masks=padding_masks, position_ids=None)
            if 'span' in argument_methods:
                x, attention_mask = self._sample_span(
                    x=x, padding_masks=padding_masks, sample_rate=self.sample_rate)

        # embedding the indexed sequence to sequence of vectors
        embedding_output = self.embedding(sequence=x, position_ids=position_ids,
                                          graph_dict=graph_dict)  # (B, T, d_model)

        if argument_methods is not None:
            if 'cutoff_row' in argument_methods:
                embedding_output = self._cutoff_embeddings(
                    embedding_output=embedding_output, padding_masks=padding_masks,
                    direction='row', cutoff_rate=self.cutoff_row_rate)
            if 'cutoff_column' in argument_methods:
                embedding_output = self._cutoff_embeddings(
                    embedding_output=embedding_output, padding_masks=padding_masks,
                    direction='column', cutoff_rate=self.cutoff_column_rate)
            if 'cutoff_random' in argument_methods:
                embedding_output = self._cutoff_embeddings(
                    embedding_output=embedding_output, padding_masks=padding_masks,
                    direction='random', cutoff_rate=self.cutoff_random_rate)
            if 'shuffle_embedding' in argument_methods:
                embedding_output = self._shuffle_embeddings(
                    embedding_output=embedding_output, padding_masks=padding_masks)

        padding_masks_input = padding_masks.unsqueeze(1).repeat(1, x.size(1), 1).unsqueeze(1)  # (B, 1, T, T)
        # running over multiple transformer blocks
        all_hidden_states = [embedding_output] if output_hidden_states else None
        all_self_attentions = [] if output_attentions else None
        for transformer in self.transformer_blocks:
            embedding_output, attn_score = transformer.forward(
                x=embedding_output, padding_masks=padding_masks_input,
                future_mask=self.future_mask, output_attentions=output_attentions,
                batch_temporal_mat=batch_temporal_mat)  # (B, T, d_model)
            if output_hidden_states:
                all_hidden_states.append(embedding_output)
            if output_attentions:
                all_self_attentions.append(attn_score)
        return embedding_output, all_hidden_states, all_self_attentions  # (B, T, d_model), list of (B, T, d_model), list of (B, head, T, T)


class BERTDownstream(nn.Module):

    def __init__(self, config, data_feature):
        super().__init__()

        self.config = config

        self.vocab_size = data_feature.get('vocab_size')
        self.usr_num = data_feature.get('usr_num')
        self.pooling = self.config.get('pooling', 'mean')
        self.d_model = self.config.get('d_model', 768)
        self.add_cls = self.config.get('add_cls', True)
        self.baseline_bert = self.config.get('baseline_bert', False)
        self.baseline_tf = self.config.get('baseline_tf', False)

        self._logger = getLogger()
        self._logger.info("Building BERTDownstream model")

        self.bert = BERT(config, data_feature)

        # Y2: attention pooling head. Token-level pooled emb that attends
        # over the full sequence with a learnable [QUERY] vector. Better
        # for tasks where pooled CLS misses fine-grained signals (long
        # trajectories' speed variation -> ETA RMSE; rare destinations'
        # token specificity -> DP macroF1).
        if self.pooling == 'attn':
            self.attn_query = nn.Parameter(torch.zeros(1, 1, self.d_model))
            nn.init.normal_(self.attn_query, std=0.02)
            self.attn_pool = nn.MultiheadAttention(
                embed_dim=self.d_model,
                num_heads=self.config.get('attn_pool_heads', 4),
                dropout=self.config.get('attn_pool_dropout', 0.1),
                batch_first=True,
            )
            self.attn_ln = nn.LayerNorm(self.d_model)

    def forward(self, x, padding_masks, batch_temporal_mat=None,
                graph_dict=None, output_hidden_states=False, output_attentions=False):
        """
        Args:
            x: (batch_size, seq_length, feat_dim) torch tensor of masked features (input)
            padding_masks: (batch_size, seq_length) boolean tensor, 1 means keep vector at this position, 0 means padding
        Returns:
            output: (batch_size, feat_dim)
        """
        if self.pooling in ['avg_first_last', 'avg_top2']:
            output_hidden_states = True

        token_emb, hidden_states, _ = self.bert(x=x, padding_masks=padding_masks,
                                                batch_temporal_mat=batch_temporal_mat, graph_dict=graph_dict,
                                                output_hidden_states=output_hidden_states,
                                                output_attentions=output_attentions)  # (batch_size, seq_length, d_model)
        if self.pooling == 'cls' or self.pooling == 'cls_before_pooler':
            if self.add_cls:
                return token_emb[:, 0, :]  # (batch_size, feat_dim)
            else:
                raise ValueError('No use cls!')
        elif self.pooling == 'mean':
            input_mask_expanded = padding_masks.unsqueeze(-1).expand(
                token_emb.size()).float()  # (batch_size, seq_length, d_model)
            sum_embeddings = torch.sum(token_emb * input_mask_expanded, 1)
            sum_mask = input_mask_expanded.sum(1)
            sum_mask = torch.clamp(sum_mask, min=1e-9)
            return sum_embeddings / sum_mask  # (batch_size, feat_dim)
        elif self.pooling == 'max':
            input_mask_expanded = padding_masks.unsqueeze(-1).expand(
                token_emb.size()).float()  # (batch_size, seq_length, d_model)
            token_emb[input_mask_expanded == 0] = float('-inf')  # Set padding tokens to large negative value
            max_over_time = torch.max(token_emb, 1)[0]
            return max_over_time  # (batch_size, feat_dim)
        elif self.pooling == "avg_first_last":
            first_hidden = hidden_states[0]  # (batch_size, seq_length, d_model)
            last_hidden = hidden_states[-1]  # (batch_size, seq_length, d_model)
            avg_emb = (first_hidden + last_hidden) / 2.0
            input_mask_expanded = padding_masks.unsqueeze(-1).expand(
                avg_emb.size()).float()  # (batch_size, seq_length, d_model)
            sum_embeddings = torch.sum(avg_emb * input_mask_expanded, 1)
            sum_mask = input_mask_expanded.sum(1)
            sum_mask = torch.clamp(sum_mask, min=1e-9)
            return sum_embeddings / sum_mask  # (batch_size, feat_dim)
        elif self.pooling == "avg_top2":
            second_last_hidden = hidden_states[-2]  # (batch_size, seq_length, d_model)
            last_hidden = hidden_states[-1]  # (batch_size, seq_length, d_model)
            avg_emb = (second_last_hidden + last_hidden) / 2.0
            input_mask_expanded = padding_masks.unsqueeze(-1).expand(
                avg_emb.size()).float()  # (batch_size, seq_length, d_model)
            sum_embeddings = torch.sum(avg_emb * input_mask_expanded, 1)
            sum_mask = input_mask_expanded.sum(1)
            sum_mask = torch.clamp(sum_mask, min=1e-9)
            return sum_embeddings / sum_mask  # (batch_size, feat_dim)
        elif self.pooling == "attn":
            # Y2: attention pooling. A learnable query attends over all tokens
            # with the padding mask zeroed. Better than CLS/mean for tasks
            # where individual token signals matter (long-trajectory speed
            # variation -> ETA RMSE; rare-destination token specificity -> DP).
            B = token_emb.size(0)
            query = self.attn_query.expand(B, -1, -1)
            key_padding_mask = ~padding_masks.bool()
            pooled, _ = self.attn_pool(
                query=query, key=token_emb, value=token_emb,
                key_padding_mask=key_padding_mask, need_weights=False)
            pooled = self.attn_ln(pooled.squeeze(1) + query.squeeze(1))
            return pooled  # (B, d_model)
        else:
            raise ValueError('Error pooling type {}'.format(self.pooling))


class MLPLayer(nn.Module):
    """
    Head for getting sentence representations over RoBERTa/BERT's CLS representation.
    """

    def __init__(self, d_model):
        super().__init__()
        self.dense = nn.Linear(d_model, d_model)
        self.activation = nn.Tanh()

    def forward(self, features):
        x = self.dense(features)
        x = self.activation(x)
        return x


class BERTPooler(nn.Module):

    def __init__(self, config, data_feature):
        super().__init__()

        self.config = config

        self.pooling = self.config.get('pooling', 'mean')
        self.add_cls = self.config.get('add_cls', True)
        self.d_model = self.config.get('d_model', 768)
        self.linear = MLPLayer(d_model=self.d_model)

        self._logger = getLogger()
        self._logger.info("Building BERTPooler model")

    def forward(self, bert_output, padding_masks, hidden_states=None):
        """
        Args:
            bert_output: (batch_size, seq_length, d_model) torch tensor of bert output
            padding_masks: (batch_size, seq_length) boolean tensor, 1 means keep vector at this position, 0 means padding
            hidden_states: list of hidden, (batch_size, seq_length, d_model)
        Returns:
            output: (batch_size, feat_dim)
        """
        token_emb = bert_output  # (batch_size, seq_length, d_model)
        if self.pooling == 'cls':
            if self.add_cls:
                return self.linear(token_emb[:, 0, :])  # (batch_size, feat_dim)
            else:
                raise ValueError('No use cls!')
        elif self.pooling == 'cls_before_pooler':
            if self.add_cls:
                return token_emb[:, 0, :]  # (batch_size, feat_dim)
            else:
                raise ValueError('No use cls!')
        elif self.pooling == 'mean':
            input_mask_expanded = padding_masks.unsqueeze(-1).expand(
                token_emb.size()).float()  # (batch_size, seq_length, d_model)
            sum_embeddings = torch.sum(token_emb * input_mask_expanded, 1)
            sum_mask = input_mask_expanded.sum(1)
            sum_mask = torch.clamp(sum_mask, min=1e-9)
            return sum_embeddings / sum_mask  # (batch_size, feat_dim)
        elif self.pooling == 'max':
            input_mask_expanded = padding_masks.unsqueeze(-1).expand(
                token_emb.size()).float()  # (batch_size, seq_length, d_model)
            token_emb[input_mask_expanded == 0] = float('-inf')  # Set padding tokens to large negative value
            max_over_time = torch.max(token_emb, 1)[0]
            return max_over_time  # (batch_size, feat_dim)
        elif self.pooling == "avg_first_last":
            first_hidden = hidden_states[0]  # (batch_size, seq_length, d_model)
            last_hidden = hidden_states[-1]  # (batch_size, seq_length, d_model)
            avg_emb = (first_hidden + last_hidden) / 2.0
            input_mask_expanded = padding_masks.unsqueeze(-1).expand(
                avg_emb.size()).float()  # (batch_size, seq_length, d_model)
            sum_embeddings = torch.sum(avg_emb * input_mask_expanded, 1)
            sum_mask = input_mask_expanded.sum(1)
            sum_mask = torch.clamp(sum_mask, min=1e-9)
            return sum_embeddings / sum_mask  # (batch_size, feat_dim)
        elif self.pooling == "avg_top2":
            second_last_hidden = hidden_states[-2]  # (batch_size, seq_length, d_model)
            last_hidden = hidden_states[-1]  # (batch_size, seq_length, d_model)
            avg_emb = (second_last_hidden + last_hidden) / 2.0
            input_mask_expanded = padding_masks.unsqueeze(-1).expand(
                avg_emb.size()).float()  # (batch_size, seq_length, d_model)
            sum_embeddings = torch.sum(avg_emb * input_mask_expanded, 1)
            sum_mask = input_mask_expanded.sum(1)
            sum_mask = torch.clamp(sum_mask, min=1e-9)
            return sum_embeddings / sum_mask  # (batch_size, feat_dim)
        else:
            raise ValueError('Error pooling type {}'.format(self.pooling))


class LinearNextLoc(nn.Module):
    def __init__(self, config, data_feature):
        super().__init__()

        self.config = config

        self.vocab_size = data_feature.get('vocab_size')
        self.usr_num = data_feature.get('usr_num')
        self.pooling = self.config.get('pooling', 'mean')
        self.d_model = self.config.get('d_model', 768)

        self._logger = getLogger()
        self._logger.info("Building Downstream LinearNextLoc model")

        self.model = BERTDownstream(config, data_feature)
        self.linear = nn.Linear(self.d_model, self.vocab_size)
        self.softmax = nn.LogSoftmax(dim=-1)

    def forward(self, x, padding_masks, batch_temporal_mat=None,
                graph_dict=None, output_hidden_states=False, output_attentions=False):
        traj_emb = self.model(x=x, padding_masks=padding_masks,
                              batch_temporal_mat=batch_temporal_mat, graph_dict=graph_dict,
                              output_hidden_states=output_hidden_states,
                              output_attentions=output_attentions)  # (B, d_model)
        nloc_pred = self.softmax(self.linear(traj_emb))  # (B, n_class)
        return nloc_pred  # (B, n_class)


class LinearETA(nn.Module):
    def __init__(self, config, data_feature):
        super().__init__()

        self.config = config

        self.vocab_size = data_feature.get('vocab_size')
        self.usr_num = data_feature.get('usr_num')
        self.pooling = self.config.get('pooling', 'mean')
        self.d_model = self.config.get('d_model', 768)

        self._logger = getLogger()
        self._logger.info("Building Downstream LinearETA model")

        self.model = BERTDownstream(config, data_feature)
        self.head_dropout = nn.Dropout(self.config.get('head_dropout', 0.3))
        self.linear = nn.Linear(self.d_model, 1)

    def forward(self, x, padding_masks, batch_temporal_mat=None,
                graph_dict=None, output_hidden_states=False, output_attentions=False):
        traj_emb = self.model(x=x, padding_masks=padding_masks,
                              batch_temporal_mat=batch_temporal_mat, graph_dict=graph_dict,
                              output_hidden_states=output_hidden_states,
                              output_attentions=output_attentions)  # (B, d_model)
        eta_pred = self.linear(self.head_dropout(traj_emb))  # (B, 1)
        return eta_pred  # (B, 1)


class LinearClassify(nn.Module):
    def __init__(self, config, data_feature):
        super().__init__()

        self.config = config

        self.usr_num = data_feature.get('usr_num')
        self.d_model = self.config.get('d_model', 768)
        self.dataset = self.config.get('dataset', '')
        self.classify_label = self.config.get('classify_label', 'vflag')

        self._logger = getLogger()
        self._logger.info("Building Downstream LinearClassify model")

        self.model = BERTDownstream(config, data_feature)
        self.head_dropout = nn.Dropout(self.config.get('head_dropout', 0.3))
        if self.classify_label == 'vflag':
            self.linear = nn.Linear(self.d_model, 2)
            if self.dataset == 'geolife':
                self.linear = nn.Linear(self.d_model, 4)
        elif self.classify_label == 'usrid':
            self.linear = nn.Linear(self.d_model, self.usr_num)
        else:
            raise ValueError('Error classify_label = {}'.format(self.classify_label))
        self.softmax = nn.LogSoftmax(dim=-1)

    def forward(self, x, padding_masks, batch_temporal_mat=None,
                graph_dict=None, output_hidden_states=False, output_attentions=False):
        traj_emb = self.model(x=x, padding_masks=padding_masks,
                              batch_temporal_mat=batch_temporal_mat, graph_dict=graph_dict,
                              output_hidden_states=output_hidden_states,
                              output_attentions=output_attentions)  # (B, d_model)
        nloc_pred = self.softmax(self.linear(self.head_dropout(traj_emb)))  # (B, n_class)
        return nloc_pred  # (B, n_class)


class LinearSim(nn.Module):
    def __init__(self, config, data_feature):
        super().__init__()

        self.config = config

        self.usr_num = data_feature.get('usr_num')
        self.d_model = self.config.get('d_model', 768)

        self._logger = getLogger()
        self._logger.info("Building Downstream LinearSim model")

        self.model = BERTDownstream(config, data_feature)

    def forward(self, x, padding_masks, batch_temporal_mat=None,
                graph_dict=None, output_hidden_states=False, output_attentions=False):
        traj_emb = self.model(x=x, padding_masks=padding_masks,
                              batch_temporal_mat=batch_temporal_mat, graph_dict=graph_dict,
                              output_hidden_states=output_hidden_states,
                              output_attentions=output_attentions)  # (B, d_model)
        return traj_emb  # (B, d_model)


class LinearDestPred(nn.Module):
    """Destination prediction: given the prefix of a trajectory, predict the final road segment."""

    def __init__(self, config, data_feature):
        super().__init__()
        self.config = config
        self.vocab_size = data_feature.get('vocab_size')
        self.d_model = self.config.get('d_model', 768)

        self._logger = getLogger()
        self._logger.info("Building Downstream LinearDestPred model")

        self.model = BERTDownstream(config, data_feature)
        self.head_dropout = nn.Dropout(self.config.get('head_dropout', 0.3))
        self.linear = nn.Linear(self.d_model, self.vocab_size)
        # When use_logits=True, return raw logits so the executor can apply
        # CrossEntropyLoss(label_smoothing=...). Default keeps backward-compatible
        # LogSoftmax output for the original NLLLoss path.
        self.use_logits = self.config.get('use_logits', False)
        self.softmax = nn.LogSoftmax(dim=-1)

    def forward(self, x, padding_masks, batch_temporal_mat=None,
                graph_dict=None, output_hidden_states=False, output_attentions=False):
        traj_emb = self.model(x=x, padding_masks=padding_masks,
                              batch_temporal_mat=batch_temporal_mat, graph_dict=graph_dict,
                              output_hidden_states=output_hidden_states,
                              output_attentions=output_attentions)  # (B, d_model)
        logits = self.linear(self.head_dropout(traj_emb))
        if self.use_logits:
            return logits
        return self.softmax(logits)  # (B, vocab_size)


class BERTLM(nn.Module):

    def __init__(self, config, data_feature):
        super().__init__()

        self.config = config

        self.vocab_size = data_feature.get('vocab_size')
        self.usr_num = data_feature.get('usr_num')
        self.d_model = self.config.get('d_model', 768)

        self._logger = getLogger()
        self._logger.info("Building BERTLM model")

        self.bert = BERT(config, data_feature)

        self.mask_l = MaskedLanguageModel(self.d_model, self.vocab_size)

    def forward(self, x, padding_masks, batch_temporal_mat=None,
                graph_dict=None, output_hidden_states=False, output_attentions=False):
        """
        Args:
            x: (batch_size, seq_length, feat_dim) torch tensor of masked features (input)
            padding_masks: (batch_size, seq_length) boolean tensor, 1 means keep vector at this position, 0 means padding
        Returns:
            output: (batch_size, seq_length, vocab_size)
        """

        x, _, _ = self.bert(x=x, padding_masks=padding_masks,
                            batch_temporal_mat=batch_temporal_mat, graph_dict=graph_dict,
                            output_hidden_states=output_hidden_states,
                            output_attentions=output_attentions)  # (B, T, d_model)
        a = self.mask_l(x)
        return a


class BERTContrastiveLM(nn.Module):

    def __init__(self, config, data_feature):
        super().__init__()

        self.config = config

        self.vocab_size = data_feature.get('vocab_size')
        self.usr_num = data_feature.get('usr_num')
        self.d_model = self.config.get('d_model', 768)
        self.pooling = self.config.get('pooling', 'mean')

        self._logger = getLogger()
        self._logger.info("Building BERTContrastiveLM model")

        self.bert = BERT(config, data_feature)

        self.mask_l = MaskedLanguageModel(self.d_model, self.vocab_size)
        self.pooler = BERTPooler(config, data_feature)

    def forward(self, contra_view1, contra_view2, argument_methods1,
                argument_methods2, masked_input, padding_masks,
                batch_temporal_mat, padding_masks1=None, padding_masks2=None,
                batch_temporal_mat1=None, batch_temporal_mat2=None,
                graph_dict=None, output_hidden_states=False, output_attentions=False):
        """
        Args:
            contra_view1: (batch_size, seq_length, feat_dim) torch tensor of masked features (input)
            contra_view2: (batch_size, seq_length, feat_dim) torch tensor of masked features (input)
            masked_input: (batch_size, seq_length, feat_dim) torch tensor of masked features (input)
            padding_masks: (batch_size, seq_length) boolean tensor, 1 means keep vector at this position, 0 means padding
            graph_dict(dict):
        Returns:
            output: (batch_size, seq_length, vocab_size)
        """
        if self.pooling in ['avg_first_last', 'avg_top2']:
            output_hidden_states = True
        if padding_masks1 is None:
            padding_masks1 = padding_masks
        if padding_masks2 is None:
            padding_masks2 = padding_masks
        if batch_temporal_mat1 is None:
            batch_temporal_mat1 = batch_temporal_mat
        if batch_temporal_mat2 is None:
            batch_temporal_mat2 = batch_temporal_mat

        out_view1, hidden_states1, _ = self.bert(x=contra_view1, padding_masks=padding_masks1,
                                                 batch_temporal_mat=batch_temporal_mat1,
                                                 argument_methods=argument_methods1, graph_dict=graph_dict,
                                                 output_hidden_states=output_hidden_states,
                                                 output_attentions=output_attentions)  # (B, T, d_model)
        pool_out_view1 = self.pooler(bert_output=out_view1, padding_masks=padding_masks1,
                                     hidden_states=hidden_states1)  # (B, d_model)

        out_view2, hidden_states2, _ = self.bert(x=contra_view2, padding_masks=padding_masks2,
                                                 batch_temporal_mat=batch_temporal_mat2,
                                                 argument_methods=argument_methods2, graph_dict=graph_dict,
                                                 output_hidden_states=output_hidden_states,
                                                 output_attentions=output_attentions)  # (B, T, d_model)
        pool_out_view2 = self.pooler(bert_output=out_view2, padding_masks=padding_masks2,
                                     hidden_states=hidden_states2)  # (B, d_model)

        bert_output, _, _ = self.bert(x=masked_input, padding_masks=padding_masks,
                                      batch_temporal_mat=batch_temporal_mat, graph_dict=graph_dict,
                                      output_hidden_states=output_hidden_states,
                                      output_attentions=output_attentions)  # (B, T, d_model)
        a = self.mask_l(bert_output)
        return pool_out_view1, pool_out_view2, a


class BERTContrastive(nn.Module):

    def __init__(self, config, data_feature):
        super().__init__()

        self.config = config
        self.pooling = self.config.get('pooling', 'mean')

        self._logger = getLogger()
        self._logger.info("Building BERTContrastive model")

        self.bert = BERT(config, data_feature)
        self.pooler = BERTPooler(config, data_feature)

    def forward(self, x, padding_masks, argument_methods, batch_temporal_mat=None,
                graph_dict=None, output_hidden_states=False, output_attentions=False):
        """
        Args:
            x: (batch_size, seq_length, feat_dim) torch tensor of masked features (input)
            padding_masks: (batch_size, seq_length) boolean tensor, 1 means keep vector at this position, 0 means padding
        Returns:
            output: (batch_size, d_model)
        """
        x, hidden_states, _ = self.bert(x=x, padding_masks=padding_masks,
                                        argument_methods=argument_methods,
                                        batch_temporal_mat=batch_temporal_mat, graph_dict=graph_dict,
                                        output_hidden_states=output_hidden_states,
                                        output_attentions=output_attentions)  # (B, T, d_model)
        x = self.pooler(bert_output=x, padding_masks=padding_masks, hidden_states=hidden_states)  # (B, d_model)
        return x


class MaskedLanguageModel(nn.Module):
    """
    predicting origin token from masked input sequence
    n-class classification problem, n-class = vocab_size
    """

    def __init__(self, hidden, vocab_size):
        """

        Args:
            hidden: output size of BERT model
            vocab_size: total vocab size
        """
        super().__init__()
        self.linear = nn.Linear(hidden, vocab_size)
        self.softmax = nn.LogSoftmax(dim=-1)

    def forward(self, x):
        return self.softmax(self.linear(x))


# ============================================================
# ST-HGNN: Spatio-Temporal Heterogeneous Graph Neural Network
# ============================================================

class STHGNNLayer(nn.Module):
    """Single ST-HGNN layer with three node types: road, POI, stay_point."""

    def __init__(self, in_features_dict, out_features, num_heads, dropout=0.6,
                 add_skip_connection=True, bias=True, concat=True):
        super().__init__()
        self.num_heads = num_heads
        self.out_features = out_features
        self.add_skip_connection = add_skip_connection
        self.concat = concat

        self.road_proj = nn.Linear(in_features_dict['road'], num_heads * out_features, bias=False)
        self.poi_proj = nn.Linear(in_features_dict.get('poi', in_features_dict['road']),
                                  num_heads * out_features, bias=False)
        self.stay_proj = nn.Linear(in_features_dict.get('stay', in_features_dict['road']),
                                   num_heads * out_features, bias=False)

        self.attn_src = nn.Parameter(torch.Tensor(1, num_heads, out_features))
        self.attn_dst = nn.Parameter(torch.Tensor(1, num_heads, out_features))

        if bias and concat:
            self.bias = nn.Parameter(torch.Tensor(num_heads * out_features))
        elif bias and not concat:
            self.bias = nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter('bias', None)

        if add_skip_connection:
            self.skip_proj = nn.Linear(in_features_dict['road'], num_heads * out_features, bias=False)
        else:
            self.register_parameter('skip_proj', None)

        self.leakyReLU = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(p=dropout)
        self.activation = nn.ELU()

        nn.init.xavier_uniform_(self.road_proj.weight)
        nn.init.xavier_uniform_(self.poi_proj.weight)
        nn.init.xavier_uniform_(self.stay_proj.weight)
        nn.init.xavier_uniform_(self.attn_src)
        nn.init.xavier_uniform_(self.attn_dst)
        if self.bias is not None:
            torch.nn.init.zeros_(self.bias)

    def _aggregate(self, src_proj, dst_proj, edge_index, num_dst_nodes):
        """Attention-based message passing from src to dst nodes."""
        src_idx, dst_idx = edge_index[0], edge_index[1]
        src_lifted = src_proj[src_idx]
        dst_lifted = dst_proj[dst_idx]

        scores = self.leakyReLU(
            (src_lifted * self.attn_src).sum(-1) + (dst_lifted * self.attn_dst).sum(-1)
        )
        scores = scores - scores.max()
        exp_scores = scores.exp()

        denom = torch.zeros(num_dst_nodes, self.num_heads, device=src_proj.device)
        denom.index_add_(0, dst_idx, exp_scores)
        attn = exp_scores / (denom[dst_idx] + 1e-16)
        attn = self.dropout(attn.unsqueeze(-1))

        out = torch.zeros(num_dst_nodes, self.num_heads, self.out_features, device=src_proj.device)
        out.index_add_(0, dst_idx, src_lifted * attn)
        return out

    def forward(self, node_features_dict, edge_index_dict):
        """
        Args:
            node_features_dict: {'road': (N_r, F_r), 'poi': (N_p, F_p), 'stay': (N_s, F_s)}
            edge_index_dict: {'road-road': (2, E), 'road-poi': (2, E), 'road-stay': (2, E)}
        Returns:
            road_out: (N_r, num_heads*out_features) or (N_r, out_features)
        """
        road_feat = self.dropout(node_features_dict['road'])
        road_proj = self.road_proj(road_feat).view(-1, self.num_heads, self.out_features)
        road_proj = self.dropout(road_proj)

        proj_dict = {'road': road_proj}
        if 'poi' in node_features_dict and node_features_dict['poi'] is not None:
            poi_feat = self.dropout(node_features_dict['poi'])
            proj_dict['poi'] = self.dropout(
                self.poi_proj(poi_feat).view(-1, self.num_heads, self.out_features))
        if 'stay' in node_features_dict and node_features_dict['stay'] is not None:
            stay_feat = self.dropout(node_features_dict['stay'])
            proj_dict['stay'] = self.dropout(
                self.stay_proj(stay_feat).view(-1, self.num_heads, self.out_features))

        num_road = road_proj.shape[0]
        aggregated = torch.zeros_like(road_proj)

        for edge_type, edge_index in edge_index_dict.items():
            if edge_index is None or edge_index.shape[1] == 0:
                continue
            src_type, dst_type = edge_type.split('-')
            if dst_type != 'road' or src_type not in proj_dict:
                continue
            aggregated = aggregated + self._aggregate(
                proj_dict[src_type], proj_dict['road'], edge_index, num_road)

        out = aggregated
        if self.add_skip_connection:
            if out.shape[-1] == road_feat.shape[-1]:
                out = out + road_feat.unsqueeze(1)
            else:
                out = out + self.skip_proj(road_feat).view(-1, self.num_heads, self.out_features)

        if self.concat:
            out = out.view(-1, self.num_heads * self.out_features)
        else:
            out = out.mean(dim=1)

        if self.bias is not None:
            out = out + self.bias

        return self.activation(out) if self.activation is not None else out


class STHGNN(nn.Module):
    """Multi-layer ST-HGNN. Same interface as GAT for drop-in replacement."""

    def __init__(self, d_model, in_feature, num_heads_per_layer, num_features_per_layer,
                 add_skip_connection=True, bias=True, dropout=0.6, avg_last=True,
                 poi_fea_dim=None, stay_fea_dim=None):
        super().__init__()
        self.d_model = d_model
        assert len(num_heads_per_layer) == len(num_features_per_layer)

        if avg_last:
            assert num_features_per_layer[-1] == d_model
        else:
            assert num_features_per_layer[-1] * num_heads_per_layer[-1] == d_model

        poi_dim = poi_fea_dim if poi_fea_dim is not None else in_feature
        stay_dim = stay_fea_dim if stay_fea_dim is not None else in_feature

        layers = []
        prev_road_dim = in_feature
        prev_poi_dim = poi_dim
        prev_stay_dim = stay_dim

        for i, (n_heads, n_feat) in enumerate(zip(num_heads_per_layer, num_features_per_layer)):
            is_last = (i == len(num_heads_per_layer) - 1)
            concat = not (is_last and avg_last)
            layer = STHGNNLayer(
                in_features_dict={'road': prev_road_dim, 'poi': prev_poi_dim, 'stay': prev_stay_dim},
                out_features=n_feat,
                num_heads=n_heads,
                dropout=dropout,
                add_skip_connection=add_skip_connection,
                bias=bias,
                concat=concat
            )
            if is_last:
                layer.activation = None
            layers.append(layer)
            out_dim = n_feat * n_heads if concat else n_feat
            prev_road_dim = out_dim
            prev_poi_dim = out_dim
            prev_stay_dim = out_dim

        self.sthgnn_net = nn.ModuleList(layers)

    def forward(self, node_features, edge_index_input, edge_prob_input, x,
                poi_features=None, stay_features=None,
                poi_edge_index=None, stay_edge_index=None):
        """
        Args:
            node_features: (vocab_size, fea_dim) road node features
            edge_index_input: (2, E) road-road edges
            edge_prob_input: (E, 1) transition probabilities (unused in STHGNN, kept for interface compat)
            x: (B, T) trajectory location IDs
            poi_features: (N_poi, fea_dim) optional
            stay_features: (N_stay, fea_dim) optional
            poi_edge_index: (2, E_rp) road-poi edges, optional
            stay_edge_index: (2, E_rs) road-stay edges, optional
        Returns:
            (B, T, d_model)
        """
        node_features_dict = {
            'road': node_features,
            'poi': poi_features,
            'stay': stay_features
        }
        edge_index_dict = {'road-road': edge_index_input}
        if poi_edge_index is not None:
            edge_index_dict['poi-road'] = poi_edge_index
        if stay_edge_index is not None:
            edge_index_dict['stay-road'] = stay_edge_index

        current = node_features_dict
        for layer in self.sthgnn_net:
            road_out = layer(current, edge_index_dict)
            current = {'road': road_out, 'poi': road_out, 'stay': road_out}

        road_emb = current['road']
        batch_size, seq_len = x.shape
        road_emb_exp = road_emb.unsqueeze(0).expand(batch_size, -1, -1)
        road_emb_flat = road_emb_exp.reshape(-1, self.d_model)
        x_flat = x.reshape(-1)
        return road_emb_flat[x_flat].reshape(batch_size, seq_len, self.d_model)


# ============================================================
# TextEncoder: lightweight text encoder for cross-modal alignment
# ============================================================

class TextEncoder(nn.Module):
    """
    Cross-modal text-side encoder (true natural-language version).

    The text branch now consumes city-agnostic natural-language sentences
    produced by text_generator.py (e.g. "An afternoon trip heading north,
    about a 37-minute ride, mostly along secondary roads ..."). Those
    sentences are encoded by a FROZEN multilingual Sentence-BERT
    ('paraphrase-multilingual-MiniLM-L12-v2', 384-d) and projected to
    d_model by a small trainable MLP. Only the projection is trained.

    Why this design (vs the old anchor-ID + shared-GAT encoder):
      - The old encoder fed anchor road IDs through the trajectory-side GAT,
        so the text branch was hard-wired to one city's road graph. That
        coupling made cross-city / zero-shot transfer impossible: road IDs
        do not carry over between BJ and Porto.
      - Natural-language sentences share a single vocabulary across cities
        (road classes, compass directions, time-of-day phrases). A trip in
        Beijing and a trip in Porto with the same description land near each
        other in SBERT space, which is exactly what zero-shot transfer needs.

    Option C — quantitative-semantic fusion:
      SBERT collapses fine numeric distinctions ("37-min" and "38-min" map to
      nearly identical vectors), which caps retrieval when many trajectories
      share a coarse description. The generator therefore appends a precise,
      city-agnostic numeric vector to each sentence as a compound payload
      "sentence \t f1,f2,...". This encoder splits the payload, runs the
      sentence through frozen SBERT (semantic channel) and the numerics through
      a small trainable MLP (quantitative channel), then fuses both to d_model.
      The numeric features carry no city identity (no road IDs / abs coords),
      so cross-city transfer is preserved while fine resolution is restored.

    Forward signature: forward(texts) -> (B, d_model).
    Legacy kwargs (road_emb_fn / coord_table / vocab_size) are accepted and
    ignored so existing call sites keep working during migration.

    The SBERT model is held in a plain list attribute so it is NOT registered
    as a submodule: it stays out of state_dict (checkpoints don't bloat by
    ~0.5 GB), is not moved by .to(), and is not flipped to train() mode by the
    executor. Encoded sentence vectors are cached by the sentence substring
    (NOT the full payload — numerics are near-unique, so caching the whole
    payload would defeat reuse); the frozen encoder + finite template vocab
    give near-100% cache hit rate after the first epoch.
    """

    NUM_ANCHORS = 5
    SCALAR_DIM = 22  # retained as class constants for outer dummy-embedding code
    NUM_FEATS = 12   # MUST match text_generator.NUM_FEATS
    FEAT_SEP = '\t'  # MUST match text_generator.FEAT_SEP

    def __init__(self, d_model, text_model_name=None, freeze_encoder=True,
                 device=torch.device('cpu'), use_anchor_attn=False,
                 anchor_attn_heads=4, random_init=False, mask_mobility_dims=None,
                 use_numeric=True):
        super().__init__()
        self._logger = getLogger()
        self.d_model = d_model
        self.device = device
        self.mask_mobility_dims = list(mask_mobility_dims) if mask_mobility_dims else []
        self.use_numeric = use_numeric
        model_name = text_model_name or 'paraphrase-multilingual-MiniLM-L12-v2'

        if not _SBERT_AVAILABLE or SentenceTransformer is None:
            raise RuntimeError(
                'TextEncoder now requires sentence-transformers. '
                'Install with `pip install sentence-transformers`.')

        st_model = SentenceTransformer(model_name, device=str(device))
        self.st_dim = st_model.get_sentence_embedding_dimension()
        # local_unordered alignment (user correction point 2): do NOT assume
        # the per-token hidden size equals st_dim (the SENTENCE embedding
        # dim, from get_sentence_embedding_dimension / pooling output) --
        # some SBERT architectures truncate or project after pooling, so the
        # pre-pooling token width can differ. Measure it directly from one
        # real forward pass instead of trusting an assumption.
        with torch.no_grad():
            _probe = st_model.encode(
                ['probe'], output_value='token_embeddings',
                show_progress_bar=False)
        self.st_token_dim = int(_probe[0].shape[-1])
        # ABLATION (text_encoder_random_init): keep the exact architecture,
        # tokenizer and pooling, but re-randomize all encoder weights so no
        # pretrained language/world knowledge survives. This is the control
        # that separates "the language prior is doing the work" from "the
        # template text is just distinguishable information": if retraining
        # with this frozen random encoder matches the pretrained one, the
        # gains were template info, not language semantics.
        if random_init:
            self._reinit_st_weights(st_model)
        self.freeze_encoder = freeze_encoder
        if freeze_encoder:
            for p in st_model.parameters():
                p.requires_grad = False
            st_model.eval()
            # keep SBERT outside nn.Module tracking — not in state_dict, not moved
            # by .to(), not flipped by .train(). Checkpoints stay compact (~2MB).
            self._st_holder = [st_model]
            self._st_module = None
        else:
            # trainable: register as a normal submodule so it is included in
            # model.parameters() / state_dict and is fine-tuned by the optimizer.
            self._st_holder = None
            self._st_module = st_model
        # cache: sentence-string -> cpu tensor (st_dim,). Keyed on sentence
        # only (NOT the full compound payload) so near-duplicate descriptions
        # share a cached encoding.
        self._cache = {}
        # local_unordered alignment: separate cache for token-level output,
        # sentence-string -> (sent_emb (st_dim,) cpu, token_emb (L, st_dim)
        # cpu already trimmed to the real (non-padding) token count via the
        # tokenizer's own attention_mask). Kept separate from self._cache so
        # the existing return_tokens=False path (every M0/A/B/C/D run) is
        # byte-for-byte unchanged -- this new cache is only ever written to
        # or read from when return_tokens=True.
        self._cache_tokens = {}

        # Option C — quantitative channel: small trainable MLP over the
        # NUM_FEATS city-agnostic numeric features appended by text_generator.
        num_hidden = max(64, d_model // 4)
        self.num_hidden = num_hidden
        self.num_enc = nn.Sequential(
            nn.Linear(self.NUM_FEATS, num_hidden),
            nn.GELU(),
            nn.Linear(num_hidden, num_hidden),
            nn.LayerNorm(num_hidden),
        )

        # Fusion: project [semantic (st_dim) || quantitative (num_hidden)] -> d_model
        fusion_in = self.st_dim + num_hidden
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
        )
        self.act = nn.GELU()
        self.in_dim = self.st_dim   # exposed for outer code
        self._logger.info(
            'TextEncoder: %s SBERT "%s" (sent=%d-d, token=%d-d) + '
            'num_enc(%d) + fusion->%d',
            'frozen' if freeze_encoder else 'trainable',
            model_name, self.st_dim, self.st_token_dim, num_hidden, d_model)

    @property
    def st_model(self):
        return self._st_module if self._st_module is not None else self._st_holder[0]

    def _split_payload(self, payload):
        """Split "sentence \t f1,f2,..." -> (sentence, [floats]*NUM_FEATS).

        Robust to old-format rows with no numeric field (all-zero feats) and
        to malformed numeric parts (padded/truncated to NUM_FEATS).
        """
        if not payload:
            return '', [0.0] * self.NUM_FEATS
        sent, sep, feat_str = payload.partition(self.FEAT_SEP)
        if not sep or not feat_str:
            return sent, [0.0] * self.NUM_FEATS
        try:
            vals = [float(x) for x in feat_str.split(',')]
        except Exception:
            vals = []
        if len(vals) < self.NUM_FEATS:
            vals = vals + [0.0] * (self.NUM_FEATS - len(vals))
        return sent, vals[:self.NUM_FEATS]

    def _live_device(self):
        """Device the trainable params currently sit on (follows model.to())."""
        try:
            return next(self.fusion.parameters()).device
        except StopIteration:
            return self.device

    def _reinit_st_weights(self, st_model):
        """
        ABLATION helper. Re-randomize every weight of the underlying HF
        transformer using the model's own init scheme, so the architecture,
        tokenizer, pooling and output dim are byte-for-byte identical to the
        pretrained tower but ZERO pretrained language/world knowledge remains.
        This is the controlled comparison for "does the language prior help,
        or is the template text just distinguishable info the GAT already has".
        """
        n_reinit = 0
        for module in st_model:
            auto = getattr(module, 'auto_model', None)
            if auto is None:
                continue
            # HF exposes init_weights() which applies _init_weights to every
            # submodule via .apply(); this is exactly the random init used
            # before pretraining, so we reproduce a never-pretrained tower.
            if hasattr(auto, 'init_weights'):
                auto.init_weights()
            else:
                auto.apply(auto._init_weights)
            n_reinit += 1
        self._logger.info(
            'TextEncoder ABLATION: re-initialized %d transformer module(s) '
            'RANDOMLY (same arch, %d-d, frozen, NO pretrained knowledge).',
            n_reinit, self.st_dim)

    @staticmethod
    def _content_mask_from_attention(attention_mask):
        """attention_mask: (T,) 1/0, right-padded, position 0 = CLS, last 1
        position = SEP (standard BERT-style tokenizer layout, confirmed by
        this repo's SBERT backend defaulting to right-padding for
        feature-extraction / non-causal models). Returns a bool (T,) mask
        that is True only at real CONTENT token positions -- CLS, SEP and
        padding all excluded. Used for local_unordered's text-side token
        matching, where CLS/SEP carry no segment-local semantics and
        padding must never be treated as a valid position.
        """
        mask = attention_mask.bool().clone()
        if mask.numel() == 0:
            return mask
        mask[0] = False  # CLS
        real_len = int(attention_mask.sum().item())
        if real_len > 0:
            mask[real_len - 1] = False  # SEP (last attended position)
        return mask

    def _encode_sentences(self, texts, return_tokens=False):
        """
        Encode a list of sentences to (B, st_dim) on the live device.
        Frozen encoder => cache by exact sentence string. Empty/missing
        sentences map to a zero vector (the parent model overrides those
        rows with the trajectory embedding via its missing-text mask).

        return_tokens=True (local_unordered alignment only; default path
        below is untouched so every existing M0/A/B/C/D run is byte-for-byte
        identical) additionally returns (token_emb, content_mask):
          token_emb: (B, L, st_dim) zero-padded to the batch's max length
          content_mask: (B, L) bool, True at real non-CLS/non-SEP/non-pad
            token positions (see _content_mask_from_attention).
        """
        dev = self._live_device()
        if not self.freeze_encoder:
            idx = [i for i, t in enumerate(texts) if t]
            nonempty = [texts[i] for i in idx]
            tok_emb_ret, mask_ret = None, None
            if nonempty:
                st = self.st_model
                if hasattr(st, 'preprocess'):
                    feats = st.preprocess(inputs=nonempty)
                elif hasattr(st, 'tokenize'):
                    feats = st.tokenize(nonempty)
                else:
                    feats = st.tokenizer(nonempty, padding=True, truncation=True,
                                         return_tensors='pt')
                feats = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v)
                         for k, v in feats.items()}
                out = st.forward(feats)
                embs = out['sentence_embedding']  # (n_nonempty, st_dim)
                if return_tokens:
                    tok_emb_ret = out['token_embeddings']  # (n_nonempty, L, st_dim)
                    attn = feats['attention_mask']
                    mask_ret = torch.stack(
                        [self._content_mask_from_attention(a) for a in attn], dim=0)
            else:
                embs = None
            ret = torch.zeros(len(texts), self.st_dim, device=dev)
            if embs is not None:
                ret[idx] = embs
            if not return_tokens:
                return ret
            L = tok_emb_ret.shape[1] if tok_emb_ret is not None else 1
            tok_out = torch.zeros(len(texts), L, self.st_token_dim, device=dev)
            mask_out = torch.zeros(len(texts), L, dtype=torch.bool, device=dev)
            if tok_emb_ret is not None:
                tok_out[idx] = tok_emb_ret
                mask_out[idx] = mask_ret.to(dev)
            return ret, tok_out, mask_out
        # SBERT lives in a plain list so model.to() does NOT move it. Sync it
        # to the live device once (idempotent) so encoding runs on GPU, not CPU.
        if getattr(self, '_st_device', None) != dev:
            self._st_holder[0] = self._st_holder[0].to(dev)
            self._st_device = dev

        if not return_tokens:
            # collect sentences not yet cached (dedup preserves order)
            pending = [t for t in texts if t and t not in self._cache]
            if pending:
                uniq = list(dict.fromkeys(pending))
                with torch.no_grad():
                    embs = self.st_model.encode(
                        uniq, convert_to_tensor=True, device=str(dev),
                        show_progress_bar=False, normalize_embeddings=False)
                embs = embs.detach().to('cpu')
                for s, e in zip(uniq, embs):
                    self._cache[s] = e

            zero = None
            out = []
            for t in texts:
                if t and t in self._cache:
                    out.append(self._cache[t])
                else:
                    if zero is None:
                        zero = torch.zeros(self.st_dim)
                    out.append(zero)
            return torch.stack(out, dim=0).to(dev)  # (B, st_dim)

        # local_unordered: also need token-level output + content mask.
        # Uses the official output_value=None path (confirmed present in the
        # installed sentence-transformers==5.4.1: SentenceTransformer.encode,
        # sentence_transformer/model.py around line 667) which returns, per
        # input, a dict with every key the forward pipeline produced
        # ('sentence_embedding', 'token_embeddings', 'attention_mask', ...)
        # computed in a SINGLE forward pass -- not two separate encode()
        # calls -- and WITHOUT trimming token_embeddings to the per-sample
        # real length (that trimming only happens in the
        # output_value="token_embeddings" branch), so attention_mask here is
        # exactly the batch-padded mask needed to build content_mask.
        # NB: convert_to_tensor is intentionally omitted -- encode() forces
        # it (and convert_to_numpy) to False whenever output_value is not
        # "sentence_embedding" (see model.py L569-571), so passing it here
        # would silently have no effect; each dict value is already a plain
        # per-sample torch.Tensor on `dev`.
        pending = [t for t in texts if t and t not in self._cache_tokens]
        if pending:
            uniq = list(dict.fromkeys(pending))
            with torch.no_grad():
                raw = self.st_model.encode(
                    uniq, output_value=None,
                    device=str(dev), show_progress_bar=False)
            for s, d in zip(uniq, raw):
                sent_emb = d['sentence_embedding'].detach().to('cpu')
                tok_emb = d['token_embeddings'].detach().to('cpu')
                attn = d['attention_mask'].detach().to('cpu')
                content_mask = self._content_mask_from_attention(attn)
                self._cache_tokens[s] = (sent_emb, tok_emb, content_mask)
                if s not in self._cache:
                    self._cache[s] = sent_emb

        max_len = 1
        for t in texts:
            if t and t in self._cache_tokens:
                max_len = max(max_len, self._cache_tokens[t][1].shape[0])

        sent_out = []
        tok_out = torch.zeros(len(texts), max_len, self.st_token_dim)
        mask_out = torch.zeros(len(texts), max_len, dtype=torch.bool)
        zero_sent = torch.zeros(self.st_dim)
        for i, t in enumerate(texts):
            if t and t in self._cache_tokens:
                sent_emb, tok_emb, content_mask = self._cache_tokens[t]
                sent_out.append(sent_emb)
                L = tok_emb.shape[0]
                tok_out[i, :L] = tok_emb
                mask_out[i, :L] = content_mask
            else:
                sent_out.append(zero_sent)
        sent_out = torch.stack(sent_out, dim=0).to(dev)
        return sent_out, tok_out.to(dev), mask_out.to(dev)

    def forward(self, texts, road_emb_fn=None, coord_table=None, vocab_size=None,
                return_tokens=False):
        """
        Args:
            texts: list of compound payloads "sentence \t f1,f2,...", length B.
                Plain sentences (no numeric field) are also accepted.
            road_emb_fn / coord_table / vocab_size: legacy kwargs, ignored.
            return_tokens: local_unordered alignment only. When True, also
                returns the raw (pre-fusion, pre-projection) SBERT token-level
                output. The sentence-level fused (B, d_model) output is
                unaffected -- identical to return_tokens=False -- so every
                existing call site (M0/A/B/C/D, return_tokens omitted) is
                byte-for-byte unchanged.
        Returns:
            return_tokens=False (default): (B, d_model) fused text embeddings.
            return_tokens=True: ((B, d_model) fused, (B, L, st_token_dim) raw
                token embeddings, (B, L) bool content mask). The token embeddings
                are NOT passed through self.fusion / self.num_enc (those mix
                in the per-row numeric channel, which has no token-level
                analogue) and are NOT projected to proj_dim -- projection is
                done by the caller's own text_token_proj (kept in
                BERTCrossModalLM, not here, since this class has no
                knowledge of proj_dim). SBERT is frozen either way; the
                numeric encoder, fusion MLP (and only those) are trained.
        """
        texts = list(texts)
        sents, feat_rows = [], []
        for p in texts:
            s, fv = self._split_payload(p)
            sents.append(s)
            feat_rows.append(fv)

        if return_tokens:
            sem, tok, tok_mask = self._encode_sentences(sents, return_tokens=True)
        else:
            sem = self._encode_sentences(sents)              # (B, st_dim), no grad
        if self.use_numeric:
            num = torch.tensor(feat_rows, dtype=torch.float32,
                               device=sem.device)           # (B, NUM_FEATS)
            if self.mask_mobility_dims:
                num[:, self.mask_mobility_dims] = 0.0
            num = self.num_enc(num)                         # (B, num_hidden)
        else:
            # clean language-only mode: the quantitative channel contributes
            # nothing data-dependent (and its MLP biases are bypassed).
            num = torch.zeros(sem.shape[0], self.num_hidden,
                              dtype=sem.dtype, device=sem.device)
        fused = torch.cat([sem, num], dim=-1)               # (B, st_dim+num_hidden)
        out = self.fusion(fused)                            # (B, d_model)
        if return_tokens:
            return out, tok, tok_mask
        return out


class AnchorBank(nn.Module):
    """
    STEP6B / V2 doc Section 5.1: Semantic Anchor Bank.

    Holds K frozen, city-agnostic anchor SENTENCES (no city names, road IDs,
    or coordinates -- see config/semantic_anchors.json) and re-encodes them
    through the SAME text_encoder + text_proj the real text branch uses, on
    every forward pass. This is intentional, not a caching oversight: the
    anchors' TEXT never changes, but their EMBEDDING must track the live
    (still-training) fusion MLP and projection head, or L_anchor would be
    aligning z_traj/z_text against a stale, disconnected target.

    The anchor list itself has no learnable parameters (no nn.Parameter) --
    "training the anchor bank" would let the model move the anchors to wherever
    is convenient, defeating the point of an external semantic reference.

    Cost: K (default 9) extra SBERT encodes per forward, each cached by
    TextEncoder's own sentence-string cache after the first batch, so the
    marginal cost after warmup is 9 tiny MLP forward passes, not 9 SBERT calls.
    """

    def __init__(self, anchor_texts):
        super().__init__()
        assert len(anchor_texts) > 0, 'AnchorBank requires at least one anchor text'
        self.anchor_texts = list(anchor_texts)

    @property
    def num_anchors(self):
        return len(self.anchor_texts)

    def encode(self, text_encoder, text_proj):
        """Returns (K, proj_dim) anchor embeddings in the SAME space as
        z_traj/z_text (i.e. after text_proj, not just after text_encoder's
        fusion). Anchors have no numeric-feature payload -- they carry pure
        functional-semantic descriptions, so they are passed as bare
        sentences (no '\\t' separator -> TextEncoder._split_payload zeros
        the numeric channel automatically)."""
        emb = text_encoder(self.anchor_texts)   # (K, d_model)
        return text_proj(emb)                   # (K, proj_dim)


def load_anchor_bank(path='config/semantic_anchors.json'):
    """Load the frozen anchor text list from config/semantic_anchors.json.
    Returns an AnchorBank module, or None if the file is missing (anchor
    loss simply stays disabled -- see BERTCrossModalLM.use_anchor)."""
    import json
    import os
    if not os.path.exists(path):
        return None
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    texts = [a['text'] for a in data['anchors']]
    return AnchorBank(texts)


# ============================================================
# BERTCrossModalLM: trajectory-text cross-modal alignment model
# ============================================================

class ProjectionHead(nn.Module):
    """MLP projection head for contrastive alignment."""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Linear(in_dim, out_dim)
        )

    def forward(self, x):
        return self.net(x)


class BERTCrossModalLM(nn.Module):
    """
    Cross-modal trajectory-text alignment model.
    Extends BERTContrastiveLM with:
    - ST-HGNN trajectory encoder (optional, via use_sthgnn flag)
    - TextEncoder for text modality
    - Cross-modal projection heads
    - Single-modal robustness (missing text/trajectory completion)
    """

    def __init__(self, config, data_feature):
        super().__init__()
        self.config = config

        self.vocab_size = data_feature.get('vocab_size')
        self.usr_num = data_feature.get('usr_num')
        self.d_model = config.get('d_model', 768)
        self.pooling = config.get('pooling', 'mean')
        self.proj_dim = config.get('proj_dim', 256)
        self.use_sthgnn = config.get('use_sthgnn', False)
        self.freeze_text_encoder = config.get('freeze_text_encoder', True)
        self.text_model_name = config.get('text_model_name',
                                          'paraphrase-multilingual-MiniLM-L12-v2')
        # ABLATION: when True, the text tower keeps the SAME architecture but
        # its weights are randomly re-initialized (no pretrained knowledge).
        self.text_encoder_random_init = config.get('text_encoder_random_init', False)
        self.device = config.get('device', torch.device('cpu'))

        self._logger = getLogger()
        self._logger.info("Building BERTCrossModalLM model")

        self.bert = BERT(config, data_feature)
        self.mask_l = MaskedLanguageModel(self.d_model, self.vocab_size)
        # 改造A (joint multi-city training): the MLM head is the ONLY vocab-sized
        # (therefore city-specific) output. When a joint run supplies
        # `joint_vocab_sizes={'bj':N1,'porto':N2}`, build one extra MLM head per
        # extra city so the shared GAT/encoder/text-tower stay a single set of
        # weights (the cross-city "language anchor") while each city keeps its
        # own token classifier. forward(city=...) selects the head; city=None
        # keeps the original single-city path untouched.
        self.joint_vocab_sizes = config.get('joint_vocab_sizes', None)
        self.mask_l_by_city = None
        if self.joint_vocab_sizes:
            self.mask_l_by_city = nn.ModuleDict({
                city: MaskedLanguageModel(self.d_model, int(vsz))
                for city, vsz in self.joint_vocab_sizes.items()
            })
        self.pooler = BERTPooler(config, data_feature)

        self.mask_mobility_dims = config.get('mask_mobility_dims', None)
        self.use_numeric = config.get('use_numeric', True)
        self.text_encoder = TextEncoder(
            d_model=self.d_model,
            text_model_name=self.text_model_name,
            freeze_encoder=self.freeze_text_encoder,
            device=self.device,
            use_anchor_attn=config.get('use_anchor_attn', False),
            anchor_attn_heads=config.get('anchor_attn_heads', 4),
            random_init=self.text_encoder_random_init,
            mask_mobility_dims=self.mask_mobility_dims,
            use_numeric=self.use_numeric,
        )

        # Buffer used by TextEncoder to look up per-anchor (lat, lon).
        # Falls back to zeros if dataset didn't provide coordinates.
        coord_table = data_feature.get('coord_table', None)
        if coord_table is None:
            coord_table = torch.zeros(self.vocab_size, 2, dtype=torch.float32)
        elif coord_table.shape[0] != self.vocab_size:
            # pad/truncate to vocab_size just in case
            fixed = torch.zeros(self.vocab_size, 2, dtype=torch.float32)
            n = min(coord_table.shape[0], self.vocab_size)
            fixed[:n] = coord_table[:n]
            coord_table = fixed
        self.register_buffer('coord_table', coord_table.float(), persistent=False)

        self.traj_proj = ProjectionHead(self.d_model, self.proj_dim)
        self.text_proj = ProjectionHead(self.d_model, self.proj_dim)
        self.local_alignment_enabled = bool(config.get('local_alignment_enabled', False))
        if self.local_alignment_enabled:
            from libcity.model.local_phrase_interval import LocalPhraseIntervalHead
            self.local_phrase_interval_head = LocalPhraseIntervalHead(
                self.d_model, self.d_model,
                hidden_dim=int(config.get('local_alignment_hidden_dim', 256)),
                temperature=float(config.get('local_alignment_temperature', 0.07)))

        # ---- local_unordered alignment (strong-baseline stage 2) ----
        # Controlled contrast against M0 (single pooled-vector global
        # alignment): replaces the sentence-vs-pooled-trajectory pairing
        # with an unordered set-vs-set match over per-road trajectory
        # tokens and per-token text tokens (text_to_traj_maxsim, see
        # loss.py). Everything else -- single-positive pairing,
        # temperature, sampling, loss weights -- stays identical to M0;
        # see the explicit mutual-exclusion assertions below and in
        # crossmodal_executor.py / run_joint.py (point 1 of the user's
        # 6-point correction: clean_alignment_only does NOT auto-disable
        # multi_positive, so local_unordered must reject it explicitly
        # rather than silently ignoring an incompatible flag).
        self.alignment_mode = config.get('alignment_mode', 'global')
        assert self.alignment_mode in ('global', 'local_unordered', 'candidate_full'), (
            f"alignment_mode must be 'global' or 'local_unordered', "
            f"got {self.alignment_mode!r}")
        self.use_local_unordered = self.alignment_mode == 'local_unordered'
        self.use_candidate = self.alignment_mode == 'candidate_full'
        if self.use_candidate:
            from libcity.model.candidate_alignment import validate_candidate_config
            validate_candidate_config(config)
            self.candidate_options = {k: config.get(k, True) for k in ('use_L', 'use_R', 'use_G')}
            self.candidate_bias = nn.Parameter(torch.tensor(0.0))
            self.candidate_local_weight = float(config.get('candidate_local_weight', 0.5))
            self.traj_token_proj = ProjectionHead(self.d_model, self.proj_dim)
            self.candidate_backend = config.get('candidate_backend', 'structured')
            if self.candidate_backend == 'cross_attention':
                from libcity.model.candidate_baselines import CrossAttentionScorer
                self.candidate_cross_attention = CrossAttentionScorer(self.proj_dim)
        if self.use_local_unordered:
            incompatible = {
                'multi_positive': config.get('multi_positive', False),
                'anchor_reweight_mode': config.get('anchor_reweight_mode', 'none'),
                'margin_ratio': config.get('margin_ratio', 0.0),
                'hard_neg_ratio': config.get('hard_neg_ratio', 0.0),
                'queue_size': config.get('queue_size', 0),
            }
            bad = []
            if incompatible['multi_positive']:
                bad.append('multi_positive=True')
            if incompatible['anchor_reweight_mode'] not in ('none', None):
                bad.append(f"anchor_reweight_mode={incompatible['anchor_reweight_mode']!r}")
            if incompatible['margin_ratio']:
                bad.append(f"margin_ratio={incompatible['margin_ratio']}")
            if incompatible['hard_neg_ratio']:
                bad.append(f"hard_neg_ratio={incompatible['hard_neg_ratio']}")
            if incompatible['queue_size']:
                bad.append(f"queue_size={incompatible['queue_size']}")
            if bad:
                raise ValueError(
                    "alignment_mode='local_unordered' is incompatible with: "
                    + ', '.join(bad) +
                    ". local_unordered keeps the SAME single-positive "
                    "pairing / temperature / sampling / loss weights as M0 "
                    "-- disable these flags rather than combining them.")
            # Token-level projection heads. Text side's input dim is the
            # ACTUAL SBERT token hidden size (self.text_encoder.st_dim),
            # which is not guaranteed to equal d_model -- do not assume
            # they match (user correction point 2). Trajectory side's
            # per-road BERT token output is already d_model-wide (see
            # _encode_traj return_tokens=True). Both heads are kept here
            # (not inside TextEncoder/BERT) because only this class knows
            # proj_dim; loss.py receives already-projected tokens.
            self.traj_token_proj = ProjectionHead(self.d_model, self.proj_dim)
            self.text_token_proj = ProjectionHead(self.text_encoder.st_token_dim, self.proj_dim)

        # ---- STEP6B: Semantic Anchor Bank (V2 doc Section 5) ----
        # aux_ratio_anchor=0 (default) disables the whole path so P0/P1
        # baselines are byte-for-byte identical to before this was added.
        self.aux_ratio_anchor = float(config.get('aux_ratio_anchor', 0.0))
        self.anchor_tau = float(config.get('anchor_tau', 0.1))
        self.use_anchor = self.aux_ratio_anchor > 0.0
        self.anchor_bank = None
        if self.use_anchor:
            anchor_path = config.get('anchor_bank_path', 'config/semantic_anchors.json')
            if not os.path.isabs(anchor_path):
                # Resolve relative paths from the repository root instead of the
                # process cwd, so run_joint.py / eval scripts work from any cwd.
                anchor_path = os.path.join(
                    os.path.dirname(
                        os.path.dirname(
                            os.path.dirname(
                                os.path.dirname(os.path.abspath(__file__))))),
                    anchor_path)
            self.anchor_bank = load_anchor_bank(anchor_path)
            if self.anchor_bank is None:
                raise RuntimeError(
                    f'aux_ratio_anchor={self.aux_ratio_anchor} > 0 but anchor bank '
                    f'file not found at {anchor_path}. Either create it or set '
                    f'aux_ratio_anchor=0 to disable L_anchor.')
            self._logger.info(
                'AnchorBank enabled: %d anchors, tau_a=%.3f, weight=%.3f',
                self.anchor_bank.num_anchors, self.anchor_tau, self.aux_ratio_anchor)

        # ---- Auxiliary region-classification head (#4) ----
        # KMeans-clustered region label per road (vocab_size,). Both traj
        # and text branches predict this from their pooled embedding so
        # they share a coarse spatial space — gives dense supervision that
        # InfoNCE on 152k items cannot. n_regions=0 disables the path.
        self.n_regions = int(data_feature.get('n_regions', 0) or 0)
        region_table = data_feature.get('region_table', None)
        if region_table is None:
            region_table = torch.zeros(self.vocab_size, dtype=torch.long)
        elif region_table.shape[0] != self.vocab_size:
            fixed = torch.zeros(self.vocab_size, dtype=torch.long)
            n = min(region_table.shape[0], self.vocab_size)
            fixed[:n] = region_table[:n]
            region_table = fixed
        self.register_buffer('region_table', region_table.long(), persistent=False)
        if self.n_regions > 0:
            self.region_head = nn.Linear(self.d_model, self.n_regions)
            # v13: separate destination-region head. Predicting the END road's
            # region forces whole-trajectory understanding (vs the start road
            # which is in the model's input directly) and directly supports
            # downstream destination prediction. Decoupled from region_head
            # so the two heads learn independent decision boundaries.
            self.dest_region_head = nn.Linear(self.d_model, self.n_regions)

        # ---- v13 auxiliary heads (downstream-task-aligned supervision) ----
        # Duration regression: predict trajectory total duration (minutes).
        # Directly supports downstream ETA. Skipped silently when off.
        self.use_duration_aux = bool(config.get('use_duration_aux', False))
        if self.use_duration_aux:
            self.duration_head = nn.Linear(self.d_model, 1)
        # User classification: predict the trajectory's usr_id. Directly
        # supports downstream classification (which is usr_flag prediction).
        self.use_user_aux = bool(config.get('use_user_aux', False))
        if self.use_user_aux:
            self.user_head = nn.Linear(self.d_model, self.usr_num)

        # Learnable temperature (CLIP-style): logit_scale = log(1/tau), init at 1/0.07
        init_scale = config.get('init_logit_scale', math.log(1.0 / 0.07))
        # Single legacy logit_scale kept for backward compatibility (some
        # downstream code reads `model.logit_scale.exp()`). The two
        # direction-specific scales below (#N4) are what the loss actually
        # uses going forward — coupling them was masking a real Recall@1
        # asymmetry on BJ (t2t 7.66% vs t->t 2.18%) because one direction
        # dominated temperature gradient.
        self.logit_scale = nn.Parameter(torch.ones([]) * init_scale)
        self.logit_scale_t2t = nn.Parameter(torch.ones([]) * init_scale)
        self.logit_scale_r2t = nn.Parameter(torch.ones([]) * init_scale)
        # Log-space clamp on the learnable temperature. loss.py also caps the
        # exp'd scale at 100, so the effective ceiling is min(exp(max), 100).
        # Left at log(200) to match the v3 baseline exactly — temperature
        # handling is intentionally NOT a variable in the D'+A ablation.
        self.logit_scale_max = config.get('logit_scale_max', math.log(200.0))

        # ---- A: dual-granularity alignment (road-segment <-> road-class) ----
        # Anchors each per-road GAT embedding to a natural-language road-class
        # phrase. This injects a text-grounded, CITY-AGNOSTIC gradient into the
        # per-road features (the 14-way highway ontology is shared across BJ &
        # Porto under D'), so a BJ-trained tower places Porto roads sensibly.
        # It also fights BJ's feature-collision problem (38k roads, coarse
        # features) by pulling same-class roads toward a shared text anchor.
        # aux_ratio_dual_align=0 disables the whole path (default, so D'+T2 can
        # be attributed cleanly before A is switched on for the ablation).
        self.aux_ratio_dual_align = float(config.get('aux_ratio_dual_align', 0.0))
        self.use_dual_align = self.aux_ratio_dual_align > 0.0
        # Cap aligned positions per step to bound the extra cost (roads repeat
        # heavily within a batch; a sample is plenty for a dense aux signal).
        self.dual_align_max_pos = int(config.get('dual_align_max_pos', 4096))
        if self.use_dual_align:
            # Phrases indexed to match node_features highway one-hot cols 1:15
            # (OSM codes 0-13). Kept inline to avoid importing text_generator.
            self.dual_class_phrases = [
                "a motorway", "a trunk road", "a primary road", "a secondary road",
                "a tertiary road", "an unclassified road", "a residential street",
                "a motorway ramp", "a trunk ramp", "a primary link",
                "a secondary link", "a tertiary link", "a living street", "a road",
            ]
            self.dual_road_proj = ProjectionHead(self.d_model, self.proj_dim)
            self.dual_phrase_proj = ProjectionHead(self.d_model, self.proj_dim)
            self.logit_scale_dual = nn.Parameter(torch.ones([]) * init_scale)

    def _encode_traj(self, x, padding_masks, batch_temporal_mat, argument_methods,
                     graph_dict, output_hidden_states=False, return_tokens=False):
        out, hidden_states, _ = self.bert(
            x=x, padding_masks=padding_masks,
            batch_temporal_mat=batch_temporal_mat,
            argument_methods=argument_methods,
            graph_dict=graph_dict,
            output_hidden_states=output_hidden_states
        )
        pooled = self.pooler(bert_output=out, padding_masks=padding_masks,
                             hidden_states=hidden_states)
        # A (dual-granularity): expose token-level BERT output (B, T, d_model)
        # so the caller can align per-segment embeddings to road-class phrases.
        if return_tokens:
            return pooled, out
        return pooled

    def _encode_traj_tokens_raw(self, x, padding_masks, batch_temporal_mat,
                                 argument_methods, graph_dict, output_hidden_states=False):
        """Shared core for local_unordered's trajectory token path -- used
        by both forward() (training) and any evaluation/diagnostic script
        that needs the identical pre-projection token embeddings + mask, so
        the two never silently drift apart (user correction point 6:
        "评测脚本可新增入口，但编码和评分核心共享").

        Returns:
            pooled: (B, d_model) same as _encode_traj's default return.
            tok: (B, T, d_model) pre-projection per-position BERT output.
            tok_mask: (B, T) bool, True at valid non-pad, non-CLS positions.
        """
        pooled, tok = self._encode_traj(
            x, padding_masks, batch_temporal_mat, argument_methods,
            graph_dict, output_hidden_states, return_tokens=True)
        # Exclude padding (padding_masks: True=valid) AND the CLS position
        # (index 0, see base_dataset.py add_cls) -- CLS is not a
        # road-segment token and must not enter the set match.
        tok_mask = padding_masks.bool().clone()
        if tok_mask.shape[1] > 0:
            tok_mask[:, 0] = False
        return pooled, tok, tok_mask

    def _encode_text_tokens_raw(self, texts):
        """Shared core for local_unordered's text token path -- see
        _encode_traj_tokens_raw's docstring for why this must be a single
        shared method rather than being re-derived in each caller.

        Returns:
            sent_emb: (B, text_fusion_dim) sentence-level embedding (same
                as self.text_encoder(texts) without return_tokens).
            tok: (B, L, st_token_dim) pre-projection per-token embeddings.
            tok_mask: (B, L) bool, True at valid content (non-pad,
                non-CLS/SEP) positions.
        """
        return self.text_encoder(texts, return_tokens=True)

    def encode_local_tokens_projected(self, contra_view1, padding_masks1,
                                       batch_temporal_mat1, argument_methods1,
                                       graph_dict, texts, output_hidden_states=False):
        """Public entry point for scoring/diagnostic scripts: returns the
        SAME projected token tensors forward()'s aux['local_tokens'] does,
        built from the SAME _encode_traj_tokens_raw / _encode_text_tokens_raw
        core forward() uses -- so a standalone evaluation script never
        re-implements (and risks drifting from) the local_unordered encoding
        path. Only valid when self.use_local_unordered is True.
        """
        assert self.use_local_unordered, (
            "encode_local_tokens_projected requires alignment_mode="
            "'local_unordered'; this checkpoint's model has "
            "use_local_unordered=False.")
        _, traj_tok, traj_tok_mask = self._encode_traj_tokens_raw(
            contra_view1, padding_masks1, batch_temporal_mat1,
            argument_methods1, graph_dict, output_hidden_states)
        _, text_tok, text_tok_mask = self._encode_text_tokens_raw(texts)
        return {
            'traj_tok': self.traj_token_proj(traj_tok),
            'traj_tok_mask': traj_tok_mask,
            'text_tok': self.text_token_proj(text_tok),
            'text_tok_mask': text_tok_mask,
        }

    def forward(self, contra_view1, contra_view2, argument_methods1, argument_methods2,
                masked_input, padding_masks, batch_temporal_mat,
                texts=None,
                padding_masks1=None, padding_masks2=None,
                batch_temporal_mat1=None, batch_temporal_mat2=None,
                graph_dict=None, output_hidden_states=False, output_attentions=False,
                city=None, compute_mlm=True, candidate_input=None):
        """
        Args:
            contra_view1/2: (B, T, F) trajectory augmented views
            masked_input: (B, T, F) masked trajectory for MLM
            padding_masks: (B, T)
            batch_temporal_mat: (B, T, T)
            texts: list of str, length B (None means skip text modality)
            graph_dict: road network graph data
        Returns:
            z_traj1: (B, proj_dim) trajectory view1 projection
            z_traj2: (B, proj_dim) trajectory view2 projection
            z_text: (B, proj_dim) or None
            mlm_pred: (B, T, vocab_size)
        """
        if self.pooling in ['avg_first_last', 'avg_top2']:
            output_hidden_states = True

        if self.config.get('local_alignment_clean_global', False):
            if candidate_input is None:
                raise ValueError('Clean global alignment requires explicit clean trajectory evidence')
            clean = candidate_input['clean'].to(masked_input.device)
            clean_mask = candidate_input['mask'].to(masked_input.device)
            clean_temporal = candidate_input['temporal'].to(masked_input.device)
            contra_view1 = contra_view2 = clean
            padding_masks1 = padding_masks2 = clean_mask
            batch_temporal_mat1 = batch_temporal_mat2 = clean_temporal
            argument_methods1 = argument_methods2 = []

        if padding_masks1 is None:
            padding_masks1 = padding_masks
        if padding_masks2 is None:
            padding_masks2 = padding_masks
        if batch_temporal_mat1 is None:
            batch_temporal_mat1 = batch_temporal_mat
        if batch_temporal_mat2 is None:
            batch_temporal_mat2 = batch_temporal_mat

        # local_unordered alignment: per-road token-level output is only
        # needed from view1 (user-confirmed decision -- NOT averaged with
        # view2, since the token-level objective has no M0 pooled-vector
        # analogue to match, and computing it for both views would double
        # the cost and change how many gradient sources each trajectory
        # contributes per batch, which is not "only alignment_mode changed").
        traj_tok1, traj_tok_mask1 = None, None
        if self.use_local_unordered:
            traj_emb1, traj_tok1, traj_tok_mask1 = self._encode_traj_tokens_raw(
                contra_view1, padding_masks1, batch_temporal_mat1,
                argument_methods1, graph_dict, output_hidden_states)
        else:
            traj_emb1 = self._encode_traj(contra_view1, padding_masks1, batch_temporal_mat1,
                                           argument_methods1, graph_dict, output_hidden_states)
        traj_emb2 = self._encode_traj(contra_view2, padding_masks2, batch_temporal_mat2,
                                       argument_methods2, graph_dict, output_hidden_states)

        z_traj1 = self.traj_proj(traj_emb1)
        z_traj2 = self.traj_proj(traj_emb2)

        z_text = None
        text_emb_raw = None  # pre-substitution copy for region aux head
        text_tok, text_tok_mask = None, None
        if texts is not None and not self.use_candidate:
            # City-agnostic text branch: encode NL sentences directly. No
            # road_emb_fn / coord_table — the text side no longer touches the
            # per-city road graph, which is what enables cross-city transfer.
            if self.use_local_unordered:
                text_emb, text_tok, text_tok_mask = self._encode_text_tokens_raw(texts)
            else:
                text_emb = self.text_encoder(texts)
            text_emb_raw = text_emb
            missing_mask = torch.tensor(
                [t == '' for t in texts], dtype=torch.bool, device=traj_emb1.device
            )
            if missing_mask.any():
                avg_traj = (traj_emb1 + traj_emb2) / 2.0
                text_emb = torch.where(missing_mask.unsqueeze(-1), avg_traj, text_emb)
                if text_tok_mask is not None:
                    # Missing text has no token-level analogue of the
                    # trajectory-substitution fallback above -- mark the
                    # whole row as having zero valid content tokens so
                    # text_to_traj_maxsim's empty-set handling (explicit
                    # error / defined fallback, not silent zeros) applies
                    # uniformly instead of a second, divergent substitution
                    # rule living inside the loss function.
                    text_tok_mask = text_tok_mask.clone()
                    text_tok_mask[missing_mask] = False
            z_text = self.text_proj(text_emb)

        # ---- STEP6B: Semantic Anchor Bank embeddings (V2 doc Section 5) ----
        # Computed here (once per forward) so the executor's anchor_alignment_loss
        # call doesn't need a second text_encoder pass. anchor_emb is None when
        # use_anchor=False or texts=None (anchor loss needs a text branch to
        # align against) -- executor must treat None as "skip this loss".
        anchor_emb = None
        if self.use_anchor and z_text is not None:
            anchor_emb = self.anchor_bank.encode(self.text_encoder, self.text_proj)

        mlm_pred = None
        if compute_mlm:
            bert_out, _, _ = self.bert(
                x=masked_input, padding_masks=padding_masks,
                batch_temporal_mat=batch_temporal_mat,
                graph_dict=graph_dict
            )
        # 改造A: route MLM through the city-specific head when joint training.
            if city is not None and self.mask_l_by_city is not None:
                mlm_pred = self.mask_l_by_city[city](bert_out)
            else:
                mlm_pred = self.mask_l(bert_out)

        # CLIP-style clamp keeps temperature from collapsing toward 0. Old
        # value (log(100)=4.605) was hit by BJ at epoch 4 — symptom of the
        # text branch being too weak, not of healthy alignment. Raised to
        # log(200) by default (overridable via config logit_scale_max).
        logit_scale_clamped = self.logit_scale.clamp(max=self.logit_scale_max)
        logit_scale_t2t_clamped = self.logit_scale_t2t.clamp(max=self.logit_scale_max)
        logit_scale_r2t_clamped = self.logit_scale_r2t.clamp(max=self.logit_scale_max)

        # ---- Auxiliary region logits + labels (#4) + dual logit_scales (#N4) ----
        # Region label per sample = the region of the trajectory's start
        # road. masked_input[:, 0, 0] is the first token's road id (after
        # CLS handling done upstream); we read the same for the contra
        # views' first non-pad token. Skip when n_regions=0 to keep the
        # forward backward-compatible.
        # The two directional logit_scales are exposed via the same aux
        # channel so all multi-output state lives in one place.
        aux = {
            'logit_scale_t2t': logit_scale_t2t_clamped.exp(),
            'logit_scale_r2t': logit_scale_r2t_clamped.exp(),
        }
        if self.local_alignment_enabled and candidate_input is not None:
            _, local_tokens = self._encode_traj(
                candidate_input['clean'].to(self.device),
                candidate_input['mask'].to(self.device),
                candidate_input['temporal'].to(self.device), [], graph_dict,
                output_hidden_states=False, return_tokens=True)
            aux['local_alignment'] = {
                'raw_tokens': local_tokens[:, 1:],
                'token_mask': candidate_input['mask'].to(self.device)[:, 1:].bool(),
            }
        if anchor_emb is not None:
            aux['anchor_emb'] = anchor_emb
        # ---- local_unordered alignment: projected token-level outputs ----
        # Projection happens HERE (inside the model), not in the loss, per
        # user correction point 2 -- loss.py's text_to_traj_maxsim receives
        # already-projected (proj_dim) tokens, same space as z_traj1/z_text,
        # so training and any inference/diagnostic reuse share one
        # projection rather than re-deriving it ad hoc at each call site.
        if self.use_local_unordered and traj_tok1 is not None and text_tok is not None:
            aux['local_tokens'] = {
                'traj_tok': self.traj_token_proj(traj_tok1),     # (B, T, proj_dim)
                'traj_tok_mask': traj_tok_mask1,                 # (B, T) bool
                'text_tok': self.text_token_proj(text_tok),      # (B, L, proj_dim)
                'text_tok_mask': text_tok_mask,                  # (B, L) bool
            }
        # Compute traj_pooled once and share across all aux heads.
        traj_pooled = None
        # Locate the last non-pad position per sample (for end-of-trajectory
        # signals). padding_masks: (B, T), True at valid positions.
        # Flip then argmax: returns the FIRST True from the front (= last True
        # of the original). For all-pad rows the result is 0 — clamped below.
        last_idx = None
        if padding_masks is not None:
            flipped = padding_masks.flip(dims=[1]).long()
            last_idx_flipped = flipped.argmax(dim=1)
            T = padding_masks.shape[1]
            last_idx = (T - 1 - last_idx_flipped).long().clamp(min=0, max=T - 1)

        if self.n_regions > 0:
            traj_pooled = (traj_emb1 + traj_emb2) / 2.0
            traj_region_logits = self.region_head(traj_pooled)
            text_region_logits = (self.region_head(text_emb_raw)
                                  if text_emb_raw is not None else None)
            # First token's road id; falls back to 0 when truly empty.
            start_ids = masked_input[:, 0, 0].long().clamp(
                min=0, max=self.vocab_size - 1)
            region_labels = self.region_table[start_ids]
            aux.update({
                'traj_region_logits': traj_region_logits,
                'text_region_logits': text_region_logits,
                'region_labels': region_labels,
            })

            # v13: destination region label = region of the LAST non-pad road.
            if last_idx is not None and hasattr(self, 'dest_region_head'):
                B = masked_input.shape[0]
                batch_arange = torch.arange(B, device=masked_input.device)
                dest_ids = masked_input[batch_arange, last_idx, 0].long().clamp(
                    min=0, max=self.vocab_size - 1)
                dest_region_labels = self.region_table[dest_ids]
                traj_dest_region_logits = self.dest_region_head(traj_pooled)
                aux.update({
                    'traj_dest_region_logits': traj_dest_region_logits,
                    'dest_region_labels': dest_region_labels,
                })

        # v13: duration regression on log(minutes+1).
        if self.use_duration_aux and last_idx is not None:
            if traj_pooled is None:
                traj_pooled = (traj_emb1 + traj_emb2) / 2.0
            B = masked_input.shape[0]
            batch_arange = torch.arange(B, device=masked_input.device)
            # masked_input feature dim 1 is unix timestamp (int seconds).
            ts_start = masked_input[batch_arange, 0, 1].float()
            ts_end = masked_input[batch_arange, last_idx, 1].float()
            duration_min = (ts_end - ts_start).clamp(min=0.0) / 60.0
            duration_target = torch.log1p(duration_min)
            duration_pred = self.duration_head(traj_pooled).squeeze(-1)
            aux.update({
                'duration_pred': duration_pred,
                'duration_target': duration_target,
            })

        # v13: user classification (usr_id at feature dim 4, same per token).
        if self.use_user_aux:
            if traj_pooled is None:
                traj_pooled = (traj_emb1 + traj_emb2) / 2.0
            user_labels = masked_input[:, 0, 4].long().clamp(
                min=0, max=self.usr_num - 1)
            user_logits = self.user_head(traj_pooled)
            aux.update({
                'user_logits': user_logits,
                'user_labels': user_labels,
            })

        # ---- A: dual-granularity alignment logits + labels ----
        if self.use_dual_align and graph_dict is not None:
            dual = self._dual_align(masked_input, padding_masks, graph_dict)
            if dual is not None:
                aux.update(dual)

        if self.use_candidate:
            if candidate_input is None:
                raise ValueError('candidate_full requires clean evidence input')
            aux['candidate'] = self.encode_candidate(candidate_input, texts, graph_dict)
            z_text = aux['candidate']['text_global'][:len(texts)]
        return z_traj1, z_traj2, z_text, mlm_pred, logit_scale_clamped.exp(), aux

    def export_trajectory_repr(self, clean_input, padding_masks, temporal, graph_dict):
        """Query-free export; call model.eval() + no_grad() for downstream use.

        Returns pre-projection pooled/tokens AND retrieval projections. No rule
        facts or query are accepted. CLS is excluded from exported token evidence.
        """
        hidden = self.pooling in ('avg_first_last', 'avg_top2')
        pooled, tokens = self._encode_traj(clean_input, padding_masks, temporal,
                                           [], graph_dict, hidden, return_tokens=True)
        out = {'pooled': pooled, 'global': self.traj_proj(pooled),
               'tokens': tokens[:, 1:], 'mask': padding_masks[:, 1:].bool()}
        if self.use_candidate:
            out['projected_tokens'] = self.traj_token_proj(tokens[:, 1:])
        return out

    def encode_candidate(self, candidate_input, texts, graph_dict, include_aux=None):
        from libcity.data.candidate_schema import expand_queries
        device = next(self.parameters()).device
        evidence = self.export_trajectory_repr(
            candidate_input['clean'].to(device), candidate_input['mask'].to(device),
            candidate_input['temporal'].to(device), graph_dict)
        queries, refinements, edits = expand_queries(
            texts, include_aux=self.training if include_aux is None else include_aux)
        sentences = [q['text'] for q in queries]
        atom_names = sorted({a for q in queries for c in q['conditions'] for a in c['atoms']})
        # Encode phrases through the same frozen/trainable text tower; no
        # ground-truth structure is read from annotations at inference.
        vectors = self.text_proj(self.text_encoder(sentences + [a + ' roads' for a in atom_names]))
        atom_lookup = {a: vectors[len(queries) + i] for i, a in enumerate(atom_names)}
        atoms = [[torch.stack([atom_lookup[a] for a in c['atoms']])
                  for c in q['conditions']] for q in queries]
        return {'traj_global': evidence['global'], 'tokens': evidence['projected_tokens'],
                'raw_tokens': evidence['tokens'],
                'token_mask': evidence['mask'], 'pooled': evidence['pooled'],
                'text_global': vectors[:len(queries)], 'query_atoms': atoms,
                'queries': queries, 'refinements': refinements, 'edits': edits}

    def _dual_align(self, masked_input, padding_masks, graph_dict):
        """Align per-road GAT embeddings to their road-class phrase.

        Returns {'dual_logits': (N, 14), 'dual_labels': (N,)} where N is the
        (capped) number of valid road positions in the batch, or None if the
        graph has no usable node features / GAT. Cross-entropy is applied in
        the executor (consistent with the region/user aux heads).
        """
        node_features = graph_dict.get('node_features', None)
        if node_features is None or node_features.shape[1] < 15:
            return None
        # Road ids at feature dim 0; keep only valid (non-pad) positions.
        ids = masked_input[:, :, 0].long()
        if padding_masks is not None:
            valid = padding_masks.bool()
        else:
            valid = torch.ones_like(ids, dtype=torch.bool)
        flat_ids = ids[valid].clamp(min=0, max=self.vocab_size - 1)  # (M,)
        if flat_ids.numel() == 0:
            return None
        # Class label = argmax of highway one-hot (node_features cols 1:15).
        hw_onehot = node_features[:, 1:15]                     # (V, 14)
        road_labels_all = hw_onehot.argmax(dim=1).long()       # (V,)
        labels = road_labels_all[flat_ids]                     # (M,)
        # Subsample to bound cost (roads repeat; a sample keeps the signal).
        if flat_ids.numel() > self.dual_align_max_pos:
            perm = torch.randperm(flat_ids.numel(), device=flat_ids.device)
            sel = perm[:self.dual_align_max_pos]
            flat_ids = flat_ids[sel]
            labels = labels[sel]
        # Per-road GAT embedding via the SHARED traj-side token embedding.
        road_emb = self._road_emb_for_text(
            flat_ids.unsqueeze(0), graph_dict).squeeze(0)      # (N, d_model)
        z_road = F.normalize(self.dual_road_proj(road_emb), dim=-1)
        # Encode the 14 class phrases via the frozen text tower (cheap).
        phrase_emb = self.text_encoder(self.dual_class_phrases)  # (14, d_model)
        z_phrase = F.normalize(self.dual_phrase_proj(phrase_emb), dim=-1)
        scale = self.logit_scale_dual.clamp(max=self.logit_scale_max).exp()
        dual_logits = scale * z_road @ z_phrase.t()             # (N, 14)
        return {'dual_logits': dual_logits, 'dual_labels': labels}

    def _road_emb_for_text(self, ids, graph_dict):
        """Look up the SHARED traj-side GAT for a (B, K) tensor of road IDs.
        Reused by TextEncoder so cross-modal text features sit in the exact
        same topological space as the trajectory tokens.
        Falls back to a zero (B, K, d_model) when GAT isn't enabled (e.g.
        baseline_bert configs) so the rest of the cross-modal pipeline still
        runs.
        """
        token_emb = getattr(self.bert.embedding, 'token_embedding', None)
        if token_emb is None or graph_dict is None:
            B, K = ids.shape
            return torch.zeros(B, K, self.d_model, device=ids.device)
        road_encoder = getattr(self.bert, 'road_encoder', 'gat')
        if road_encoder == 'id':
            return token_emb(ids)
        if road_encoder == 'mlp':
            return token_emb(graph_dict['node_features'])[ids]
        return token_emb(
            node_features=graph_dict['node_features'],
            edge_index_input=graph_dict['edge_index'],
            edge_prob_input=graph_dict['loc_trans_prob'],
            x=ids,
        )


