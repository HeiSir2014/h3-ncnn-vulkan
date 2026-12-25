// SPDX-License-Identifier: Apache-2.0
#include "transformer_graph.h"
#include "transformer_tiles.h"
#include "h3_config.h"

#include <algorithm>
#include <sstream>

namespace h3
{
namespace
{
void append_node(MemoryGraph& graph, MemoryNode&& node)
{
    for (const auto& output : node.outputs)
        graph.producers.emplace(output, graph.nodes.size());
    graph.nodes.push_back(std::move(node));
}

bool add_fanout(std::string& error, MemoryGraph& result, std::vector<MemoryNode>& nodes)
{
    struct Buffer
    {
        size_t producer;
        std::vector<std::pair<size_t, size_t>> consumers;
    };
    std::map<std::string, Buffer> buffers;
    for (size_t i = 0; i < nodes.size(); i++)
    {
        const auto& node = nodes[i];
        for (size_t j = 0; j < node.inputs.size(); j++)
        {
            const auto it = buffers.find(node.inputs[j]);
            if (it == buffers.end())
            {
                error = "undefined input in rough graph: " + node.inputs[j];
                return false;
            }
            it->second.consumers.emplace_back(i, j);
        }
        for (const auto& name : node.outputs)
        {
            if (!buffers.emplace(name, Buffer { i, {} }).second)
            {
                error = "duplicate output in rough graph: " + name;
                return false;
            }
        }
    }

    size_t index = 0;
    std::vector<std::vector<MemoryNode>> splits(nodes.size());
    for (const auto& [name, buffer] : buffers)
    {
        if (buffer.consumers.size() < 2)
            continue;
        const std::string prefix = "rough_split_" + std::to_string(index++);
        MemoryNode split { "Split", prefix, { name }, {}, {}, {} };
        for (const auto& [row, edge] : buffer.consumers)
        {
            const std::string branch = prefix + "_" + std::to_string(split.outputs.size());
            nodes[row].inputs[edge] = branch;
            split.outputs.push_back(branch);
        }
        splits[buffer.producer].push_back(std::move(split));
    }

    for (size_t i = 0; i < nodes.size(); i++)
    {
        append_node(result, std::move(nodes[i]));
        for (auto& split : splits[i])
            append_node(result, std::move(split));
    }
    return true;
}

bool parameter_enabled(const MemoryNode& node, int key)
{
    const auto it = node.parameters.find(key);
    return it != node.parameters.end() && it->second != "0";
}

bool tiled_attention(const MemoryNode& node)
{
    return node.type == "SDPA" && node.inputs.size() == 3 && node.outputs.size() == 1 && !parameter_enabled(node, 5)
        && !parameter_enabled(node, 7) && !parameter_enabled(node, 18) && !node.parameters.count(19);
}

// Keep RoPE and normalization in their original layouts. Only change a
// single-use producer immediately before an attention K or V input.
void pack_attention_inputs(MemoryGraph& graph)
{
    std::map<std::string, size_t> uses;
    for (const auto& node : graph.nodes)
        for (const auto& input : node.inputs)
            uses[input]++;
    const auto producer = [&](const std::string& blob) -> MemoryNode*
    {
        const auto it = graph.producers.find(blob);
        return it == graph.producers.end() ? nullptr : &graph.nodes[it->second];
    };
    const std::map<int, std::string> axis = { { 0, "2" } };
    const auto permutes_heads = [&](const MemoryNode* p)
    {
        if (!p || p->type != "Permute" || p->inputs.size() != 1 || p->outputs.size() != 1 || p->parameters != axis)
            return false;
        p = producer(p->inputs[0]);
        if (p && p->type == "RMSNorm" && p->inputs.size() == 1 && !p->parameters.count(31))
            p = producer(p->inputs[0]);
        return p && p->type == "Reshape" && p->inputs.size() == 1 && p->outputs.size() == 1
            && p->parameters == std::map<int, std::string> { { 6, "128,56,0h" } };
    };
    const auto joins_heads = [&](const MemoryNode* p)
    {
        if (!p || p->type != "Concat" || p->inputs.size() != 2 || p->outputs.size() != 1 || p->parameters != axis)
            return false;
        const auto* rope = producer(p->inputs[0]);
        const auto* slice = producer(p->inputs[1]);
        return rope && rope->type == "RotaryEmbed" && rope->inputs.size() == 3 && rope->outputs.size() == 1
            && !rope->parameters.count(31) && slice && slice->type == "Slice" && slice->inputs.size() == 1
            && slice->outputs == std::vector<std::string> { rope->inputs[0], p->inputs[1] }
            && slice->parameters == std::map<int, std::string> { { -23300, "2,96,-233" }, { 1, "2" } }
            && permutes_heads(producer(slice->inputs[0]));
    };
    for (const auto& node : graph.nodes)
    {
        if (!tiled_attention(node) && !(node.type == "H3AttentionTiles" && node.inputs.size() == 3))
            continue;
        const auto* q = producer(node.inputs[0]);
        auto* k = producer(node.inputs[1]);
        auto* v = producer(node.inputs[2]);
        if ((!permutes_heads(q) && !joins_heads(q)) || (!permutes_heads(k) && !joins_heads(k))
            || !permutes_heads(v) || uses[node.inputs[1]] != 1 || uses[node.inputs[2]] != 1)
            continue;
        for (auto* source : { k, v })
        {
            source->parameters[1] = source->type == "Permute" ? "1" : "0";
            source->type = "H3AttentionLayout";
        }
    }
}

void segment_reference_kv(std::vector<MemoryNode>& nodes)
{
    std::map<std::string, size_t> uses;
    for (const auto& node : nodes)
        for (const auto& input : node.inputs)
            uses[input]++;

    for (size_t i = 0; i + 1 < nodes.size(); i++)
    {
        auto& cache = nodes[i];
        auto& attention = nodes[i + 1];
        if (cache.type != "H3ReferenceKV" || !tiled_attention(attention) || cache.inputs.size() != 2
            || cache.outputs.size() != 2 || attention.inputs[1] != cache.outputs[0] || attention.inputs[2] != cache.outputs[1])
            continue;
        const auto slot = cache.parameters.find(0);
        if (slot == cache.parameters.end() || uses[cache.inputs[0]] != 1 || uses[cache.inputs[1]] != 1 || uses[cache.outputs[0]] != 1
            || uses[cache.outputs[1]] != 1)
            continue;

        attention.type = "H3AttentionTiles";
        attention.inputs[1] = cache.inputs[0];
        attention.inputs[2] = cache.inputs[1];
        attention.parameters[19] = slot->second;
        cache.type.clear();
    }
    nodes.erase(std::remove_if(nodes.begin(), nodes.end(), [](const MemoryNode& node) { return node.type.empty(); }), nodes.end());
}

MemoryGraph make_rough_graph(std::string& error, const MemoryGraph& core, bool segmented)
{
    std::vector<MemoryNode> nodes;
    std::map<std::string, std::string> aliases;
    int attentions = 0;
    bool block_pending = false, packed = false, video_cropped = false, audio_cropped = false;
    for (auto node : core.nodes)
    {
        for (auto& input : node.inputs)
        {
            const auto it = aliases.find(input);
            if (it != aliases.end())
                input = it->second;
        }
        if (node.type == "Split")
        {
            if (node.inputs.size() != 1)
            {
                error = "unsupported Split in transformer core";
                return {};
            }
            for (const auto& output : node.outputs)
                aliases.emplace(output, node.inputs[0]);
            continue;
        }

        if (node.type == "Gemm" && node.name.size() > 8 && node.name.compare(0, 6, "adaln_") == 0
            && (node.name.compare(8, std::string::npos, "_expanded") == 0
                || node.name.compare(8, std::string::npos, "_attention_expanded") == 0))
        {
            if (block_pending)
            {
                error = "missing attention in transformer block";
                return {};
            }
            block_pending = true;
        }
        else if (node.type == "SDPA" && block_pending)
        {
            if (node.inputs.size() != 3 || node.outputs.size() != 1)
            {
                error = "unsupported attention layout in " + node.name;
                return {};
            }
            const std::string prefix = "rough_kv_" + std::to_string(attentions);
            const std::string key = prefix + "_key", value = prefix + "_value";
            nodes.push_back({ "H3ReferenceKV", prefix, { node.inputs[1], node.inputs[2] }, { key, value },
                { { 0, std::to_string(attentions++) } }, {} });
            node.inputs[1] = key;
            node.inputs[2] = value;
            block_pending = false;
        }

        if (node.name == "pack_modalities")
        {
            if (node.type != "Concat" || node.inputs.size() != 3 || node.outputs != std::vector<std::string> { "hidden_0" })
            {
                error = "unsupported transformer modality packing";
                return {};
            }
            nodes.push_back({ "Concat", "pack_active", { node.inputs[1], node.inputs[2] }, { "active_modalities" },
                { { 0, "0" } }, {} });
            packed = true;
        }
        else if (node.name == "video_rows" || node.name == "audio_rows")
        {
            if (node.type != "Crop" || node.inputs.size() != 3 || node.outputs.size() != 1)
            {
                error = "unsupported transformer modality crop";
                return {};
            }
            node.quoted_parameters = { 19, 20, 21 };
            if (node.name == "video_rows")
            {
                node.inputs = { node.inputs[0], "video", "audio" };
                node.parameters = { { 19, "-(0h,+(1h,2h))" }, { 20, "-(0h,2h)" }, { 21, "0" } };
                video_cropped = true;
            }
            else
            {
                node.inputs = { node.inputs[0], "audio" };
                node.parameters = { { 19, "-(0h,1h)" }, { 20, "0h" }, { 21, "0" } };
                audio_cropped = true;
            }
        }
        nodes.push_back(std::move(node));
    }
    if (attentions != kDiTBlocks || block_pending || !packed || !video_cropped || !audio_cropped)
    {
        error = "transformer graph does not support rough mode";
        return {};
    }
    MemoryGraph result;
    result.loading_source_mapping = core.loading_source_mapping;
    result.gemm_unscaled_rows = core.gemm_unscaled_rows;
    if (segmented)
        segment_reference_kv(nodes);
    if (!add_fanout(error, result, nodes))
        return { };
    return result;
}

bool row_gemm(const MemoryNode& node)
{
    // Dynamic, untransposed A and a two-dimensional, untransposed output.
    if (node.type == "QuantGemm")
        return true;
    return node.type == "Gemm" && !parameter_enabled(node, 2) && !parameter_enabled(node, 4)
        && !parameter_enabled(node, 11) && !parameter_enabled(node, 14);
}

size_t tiled_region_length(const std::vector<MemoryNode>& nodes, size_t i)
{
    const auto& up = nodes[i];
    if (i + 1 >= nodes.size() || !row_gemm(up) || up.outputs.size() != 1)
        return 0;
    const auto& slice = nodes[i + 1];
    const auto axis = slice.parameters.find(1);
    if (slice.type != "Slice" || slice.inputs != up.outputs || axis == slice.parameters.end() || axis->second != "1")
        return 0;
    // AdaLN expands the selector and splits six modulation vectors.
    if (up.inputs.size() == 3 && !parameter_enabled(up, 5) && !parameter_enabled(up, 6)
        && up.name.compare(0, 6, "adaln_") == 0 && slice.outputs.size() == 6)
        return 2;
    // FFN regions include both projections and the gated activation.
    const bool up_const_b = (up.type == "QuantGemm") || parameter_enabled(up, 5);
    if (up.inputs.size() != 1 || !up_const_b || slice.outputs.size() != 2 || i + 4 >= nodes.size())
        return 0;
    const auto& swish = nodes[i + 2];
    const auto& mul = nodes[i + 3];
    const auto& down = nodes[i + 4];
    const bool down_const_b = (down.type == "QuantGemm") || parameter_enabled(down, 5);
    if (swish.type != "Swish" || swish.inputs != std::vector<std::string> { slice.outputs[1] }
        || swish.outputs.size() != 1 || mul.type != "BinaryOp"
        || mul.inputs != std::vector<std::string> { slice.outputs[0], swish.outputs[0] } || mul.outputs.size() != 1
        || !row_gemm(down) || !down_const_b || down.inputs != mul.outputs || down.outputs.size() != 1)
        return 0;
    return 5;
}

bool ffn_projection(const MemoryNode& node, int n, int k)
{
    // Match the constant transposed B and the bias-free, auto-packed BF16 output.
    if (!node.quoted_parameters.empty())
        return false;
    const std::map<int, std::string> weights {
        { 3, "1" }, { 5, "1" }, { 6, "1" }, { 8, std::to_string(n) }, { 9, std::to_string(k) }, { 10, "-1" }
    };
    for (const auto& [key, value] : weights)
    {
        auto it = node.parameters.find(key);
        if (it == node.parameters.end() || it->second != value)
            return false;
    }
    for (const auto& [key, value] : node.parameters)
    {
        if (weights.count(key))
            continue;
        if (key == 0 || key == 1)
        {
            if (value == "1" || value == "1.0")
                continue;
        }
        else if ((key == 2 || key == 4 || key == 7 || (key >= 11 && key <= 14) || key == 18 || key == 31)
            && value == "0")
            continue;
        return false;
    }
    return true;
}

bool fusable_ffn(const std::vector<MemoryNode>& nodes, size_t i)
{
    if (nodes[i].type != "Gemm" || nodes[i + 4].type != "Gemm")
        return false;
    const auto& slice = nodes[i + 1];
    return ffn_projection(nodes[i], 2 * kDiTFfnWidth, kDiTWidth)
        && slice.quoted_parameters.empty() && nodes[i + 3].quoted_parameters.empty()
        && slice.parameters == std::map<int, std::string> { { -23300, "2,-233,-233" }, { 1, "1" } }
        && nodes[i + 2].parameters.empty()
        && nodes[i + 3].parameters == std::map<int, std::string> { { 0, "2" } }
        && ffn_projection(nodes[i + 4], kDiTWidth, kDiTFfnWidth);
}
bool is_quant_ffn_gemm(const MemoryNode& node, int expected_n, int expected_k)
{
    if (node.type != "QuantGemm" || node.inputs.size() != 1 || node.outputs.size() != 1)
        return false;
    const auto qt = node.parameters.find(0);
    const auto n = node.parameters.find(1);
    const auto k = node.parameters.find(2);
    if (qt == node.parameters.end() || n == node.parameters.end() || k == node.parameters.end())
        return false;
    return (qt->second == "5" || qt->second == "6")
        && n->second == std::to_string(expected_n)
        && k->second == std::to_string(expected_k);
}

bool fusable_quant_ffn(const std::vector<MemoryNode>& nodes, size_t i)
{
    const auto& slice = nodes[i + 1];
    return is_quant_ffn_gemm(nodes[i], 2 * kDiTFfnWidth, kDiTWidth)
        && slice.quoted_parameters.empty() && nodes[i + 3].quoted_parameters.empty()
        && slice.parameters == std::map<int, std::string> { { -23300, "2,-233,-233" }, { 1, "1" } }
        && nodes[i + 2].parameters.empty()
        && nodes[i + 3].parameters == std::map<int, std::string> { { 0, "2" } }
        && is_quant_ffn_gemm(nodes[i + 4], kDiTWidth, kDiTFfnWidth);
}

bool is_headgroup_qkv_gemm(const MemoryNode& node)
{
    if (node.type != "QuantGemm" || node.inputs.size() != 1 || node.outputs.size() != 1)
        return false;
    const auto qt = node.parameters.find(0);
    const auto n = node.parameters.find(1);
    const auto k = node.parameters.find(2);
    if (qt == node.parameters.end() || n == node.parameters.end() || k == node.parameters.end())
        return false;
    return (qt->second == "5" || qt->second == "6")
        && n->second == std::to_string(kDiTHeads * kDiTHeadWidth)
        && k->second == std::to_string(kDiTWidth);
}

bool match_headgroup_attention(const std::vector<MemoryNode>& nodes, size_t i,
    const std::map<std::string, size_t>& consumers)
{
    if (i + 20 >= nodes.size())
        return false;
    const auto& split = nodes[i];
    if (split.type != "Split" || split.inputs.size() != 1 || split.outputs.size() != 3)
        return false;
    const auto& q_gemm = nodes[i + 1];
    const auto& q_resh = nodes[i + 2];
    const auto& q_norm = nodes[i + 3];
    const auto& q_perm = nodes[i + 4];
    const auto& k_gemm = nodes[i + 5];
    const auto& k_resh = nodes[i + 6];
    const auto& k_norm = nodes[i + 7];
    const auto& k_perm = nodes[i + 8];
    const auto& v_gemm = nodes[i + 9];
    const auto& v_resh = nodes[i + 10];
    const auto& v_perm = nodes[i + 11];
    const auto& q_slice = nodes[i + 12];
    const auto& q_rope = nodes[i + 13];
    const auto& q_cat = nodes[i + 14];
    const auto& k_slice = nodes[i + 15];
    const auto& k_rope = nodes[i + 16];
    const auto& k_cat = nodes[i + 17];
    const auto& sdpa = nodes[i + 18];
    const auto& out_perm = nodes[i + 19];
    const auto& out_resh = nodes[i + 20];

    if (!is_headgroup_qkv_gemm(q_gemm) || !is_headgroup_qkv_gemm(k_gemm) || !is_headgroup_qkv_gemm(v_gemm))
        return false;
    // Verify q/k/v each consume one distinct branch of split
    std::vector<std::string> split_outs = split.outputs;
    std::vector<std::string> gemm_ins = { q_gemm.inputs[0], k_gemm.inputs[0], v_gemm.inputs[0] };
    std::sort(split_outs.begin(), split_outs.end());
    std::sort(gemm_ins.begin(), gemm_ins.end());
    if (split_outs != gemm_ins)
        return false;

    const std::map<int, std::string> resh_heads { { 6, "128,56,0h" } };
    const std::map<int, std::string> resh_out { { 6, "7168,0c" } };
    const std::map<int, std::string> perm_axis2 { { 0, "2" } };
    const std::map<int, std::string> slice_96 { { -23300, "2,96,-233" }, { 1, "2" } };

    if (q_resh.type != "Reshape" || q_resh.inputs != q_gemm.outputs || q_resh.parameters != resh_heads) return false;
    if (q_norm.type != "RMSNorm" || q_norm.inputs != q_resh.outputs || q_norm.outputs.size() != 1) return false;
    if (q_perm.type != "Permute" || q_perm.inputs != q_norm.outputs || q_perm.parameters != perm_axis2) return false;

    if (k_resh.type != "Reshape" || k_resh.inputs != k_gemm.outputs || k_resh.parameters != resh_heads) return false;
    if (k_norm.type != "RMSNorm" || k_norm.inputs != k_resh.outputs || k_norm.outputs.size() != 1) return false;
    if (k_perm.type != "Permute" || k_perm.inputs != k_norm.outputs || k_perm.parameters != perm_axis2) return false;

    if (v_resh.type != "Reshape" || v_resh.inputs != v_gemm.outputs || v_resh.parameters != resh_heads) return false;
    if (v_perm.type != "Permute" || v_perm.inputs != v_resh.outputs || v_perm.parameters != perm_axis2) return false;

    if (q_slice.type != "Slice" || q_slice.inputs != q_perm.outputs || q_slice.outputs.size() != 2 || q_slice.parameters != slice_96) return false;
    if (q_rope.type != "RotaryEmbed" || q_rope.inputs.size() != 3 || q_rope.inputs[0] != q_slice.outputs[0] || q_rope.outputs.size() != 1) return false;
    if (q_cat.type != "Concat" || q_cat.inputs != std::vector<std::string> { q_rope.outputs[0], q_slice.outputs[1] } || q_cat.parameters != perm_axis2) return false;

    if (k_slice.type != "Slice" || k_slice.inputs != k_perm.outputs || k_slice.outputs.size() != 2 || k_slice.parameters != slice_96) return false;
    if (k_rope.type != "RotaryEmbed" || k_rope.inputs.size() != 3 || k_rope.inputs[0] != k_slice.outputs[0] || k_rope.outputs.size() != 1) return false;
    if (k_cat.type != "Concat" || k_cat.inputs != std::vector<std::string> { k_rope.outputs[0], k_slice.outputs[1] } || k_cat.parameters != perm_axis2) return false;

    if (!tiled_attention(sdpa) || sdpa.inputs != std::vector<std::string> { q_cat.outputs[0], k_cat.outputs[0], v_perm.outputs[0] }) return false;
    if (out_perm.type != "Permute" || out_perm.inputs != sdpa.outputs || out_perm.parameters != perm_axis2) return false;
    if (out_resh.type != "Reshape" || out_resh.inputs != out_perm.outputs || out_resh.outputs.size() != 1 || out_resh.parameters != resh_out) return false;

    // Ensure no intermediate blob in [i..i+19] is consumed outside this region
    for (size_t j = 0; j < 20; j++)
        for (const auto& out : nodes[i + j].outputs)
        {
            const auto it = consumers.find(out);
            if (it == consumers.end() || it->second != 1)
                return false;
        }
    return true;
}
}

void prepare_transformer_graph(std::string& error, MemoryGraph& graph, bool rough, int ffn_rows, int keep_weights,
    bool segmented, bool pack_kv, bool scaled_fp16, bool headgroup_qkv)
{
    if (rough)
    {
        graph = make_rough_graph(error, graph, segmented);
        if (!error.empty())
            return;
    }

    // Fuse adaln_XX_expanded + adaln_XX_params + 4x(mul+add) AND final_expanded + final_params + (mul+add)
    // into zero-workspace H3AdaLNAffine / H3AdaLNGate reading directly from tiny [32256|10752, K] raw tables.
    {
        auto& nodes = graph.nodes;
        std::map<std::string, size_t> use_count;
        std::map<std::string, std::vector<size_t>> use_indices;
        for (size_t idx = 0; idx < nodes.size(); ++idx)
            for (const auto& inp : nodes[idx].inputs)
            {
                use_count[inp]++;
                use_indices[inp].push_back(idx);
            }

        auto is_binop = [&](size_t idx, const char* op) -> bool
        {
            if (idx >= nodes.size() || nodes[idx].type != "BinaryOp" || nodes[idx].inputs.size() != 2 || nodes[idx].outputs.size() != 1)
                return false;
            auto it = nodes[idx].parameters.find(0);
            const std::string val = (it == nodes[idx].parameters.end()) ? "0" : it->second;
            return val == op;
        };

        auto match_affine = [&](const std::string& scale_b, const std::string& shift_b,
            size_t& mul_idx, size_t& add_idx, std::string& x_in) -> bool
        {
            if (use_count[scale_b] != 1 || use_count[shift_b] != 1)
                return false;
            mul_idx = use_indices[scale_b][0];
            add_idx = use_indices[shift_b][0];
            if (!is_binop(mul_idx, "2") || !is_binop(add_idx, "0"))
                return false;
            const std::string& mul_out = nodes[mul_idx].outputs[0];
            if (use_count[mul_out] != 1)
                return false;
            const auto& ai = nodes[add_idx].inputs;
            if (!((ai[0] == mul_out && ai[1] == shift_b) || (ai[1] == mul_out && ai[0] == shift_b)))
                return false;
            const auto& mi = nodes[mul_idx].inputs;
            x_in = (mi[0] == scale_b) ? mi[1] : mi[0];
            return true;
        };

        auto match_gate = [&](const std::string& gate_b,
            size_t& mul_idx, size_t& add_idx, std::string& res_in, std::string& x_in) -> bool
        {
            if (use_count[gate_b] != 1)
                return false;
            mul_idx = use_indices[gate_b][0];
            if (!is_binop(mul_idx, "2"))
                return false;
            const std::string& mul_out = nodes[mul_idx].outputs[0];
            if (use_count[mul_out] != 1)
                return false;
            add_idx = use_indices[mul_out][0];
            if (!is_binop(add_idx, "0"))
                return false;
            const auto& mi = nodes[mul_idx].inputs;
            x_in = (mi[0] == gate_b) ? mi[1] : mi[0];
            const auto& ai = nodes[add_idx].inputs;
            res_in = (ai[0] == mul_out) ? ai[1] : ai[0];
            return true;
        };

        std::vector<bool> drop(nodes.size(), false);
        std::map<size_t, std::vector<MemoryNode>> replacements;
        int fused_blocks = 0;

        for (size_t i = 0; i + 1 < nodes.size(); ++i)
        {
            const auto& exp = nodes[i];
            const auto& slc = nodes[i + 1];
            if (exp.type != "Gemm" || exp.inputs.size() != 3 || exp.outputs.size() != 1)
                continue;
            if (slc.type != "Slice" || slc.inputs.size() != 1 || slc.inputs[0] != exp.outputs[0])
                continue;
            if (use_count[exp.outputs[0]] != 1)
                continue;

            if (exp.name == "final_expanded" && slc.outputs.size() == 2)
            {
                size_t m_mul, m_add;
                std::string xf;
                if (match_affine(slc.outputs[1], slc.outputs[0], m_mul, m_add, xf))
                {
                    drop[i] = drop[i + 1] = drop[m_mul] = drop[m_add] = true;
                    replacements[m_add] = {
                        { "H3AdaLNAffine", nodes[m_add].name + "_adaln", { xf, exp.inputs[0], exp.inputs[1] },
                          nodes[m_add].outputs, { { 0, "0" } }, {} }
                    };
                    fused_blocks++;
                }
                continue;
            }

            if (exp.name.find("adaln_") != 0 || exp.name.rfind("_expanded") != exp.name.size() - 9 || slc.outputs.size() != 6)
                continue;

            size_t ma_mul, ma_add, ga_mul, ga_add, mf_mul, mf_add, gf_mul, gf_add;
            std::string xa, res_a, x_ga, xf, res_f, x_gf;
            if (!match_affine(slc.outputs[1], slc.outputs[0], ma_mul, ma_add, xa)) continue;
            if (!match_gate(slc.outputs[2], ga_mul, ga_add, res_a, x_ga)) continue;
            if (!match_affine(slc.outputs[4], slc.outputs[3], mf_mul, mf_add, xf)) continue;
            if (!match_gate(slc.outputs[5], gf_mul, gf_add, res_f, x_gf)) continue;

            const std::string pfx = exp.name + "_f";
            const std::string s0 = pfx + "_s0", s1 = pfx + "_s1", s2 = pfx + "_s2", s3 = pfx + "_s3";
            const std::string r0 = pfx + "_r0", r1 = pfx + "_r1", r2 = pfx + "_r2", r3 = pfx + "_r3";

            drop[i] = drop[i + 1] = true;
            drop[ma_mul] = drop[ga_mul] = drop[mf_mul] = drop[gf_mul] = true;
            drop[ma_add] = drop[ga_add] = drop[mf_add] = drop[gf_add] = true;

            replacements[i] = {
                { "Split", pfx + "_sel_split", { exp.inputs[0] }, { s0, s1, s2, s3 }, {}, {} },
                { "Split", pfx + "_raw_split", { exp.inputs[1] }, { r0, r1, r2, r3 }, {}, {} },
            };
            replacements[ma_add] = {
                { "H3AdaLNAffine", nodes[ma_add].name + "_adaln", { xa, s0, r0 }, nodes[ma_add].outputs, { { 0, "0" } }, {} }
            };
            replacements[ga_add] = {
                { "H3AdaLNGate", nodes[ga_add].name + "_adaln", { res_a, x_ga, s1, r1 }, nodes[ga_add].outputs, { { 0, "2" } }, {} }
            };
            replacements[mf_add] = {
                { "H3AdaLNAffine", nodes[mf_add].name + "_adaln", { xf, s2, r2 }, nodes[mf_add].outputs, { { 0, "3" } }, {} }
            };
            replacements[gf_add] = {
                { "H3AdaLNGate", nodes[gf_add].name + "_adaln", { res_f, x_gf, s3, r3 }, nodes[gf_add].outputs, { { 0, "5" } }, {} }
            };
            fused_blocks++;
        }

        if (fused_blocks > 0)
        {
            std::vector<MemoryNode> old_nodes;
            old_nodes.swap(graph.nodes);
            graph.nodes.reserve(old_nodes.size());
            graph.producers.clear();
            for (size_t idx = 0; idx < old_nodes.size(); ++idx)
            {
                auto rep = replacements.find(idx);
                if (rep != replacements.end())
                {
                    for (auto& rn : rep->second)
                        append_node(graph, std::move(rn));
                    continue;
                }
                if (!drop[idx])
                    append_node(graph, std::move(old_nodes[idx]));
            }
        }
    }

    std::vector<MemoryNode> source;
    source.swap(graph.nodes);
    graph.producers.clear();
    std::map<std::string, size_t> consumers;
    for (const auto& node : source)
        for (const auto& input : node.inputs)
            consumers[input]++;
    for (size_t i = 0; i < source.size();)
    {
        if (headgroup_qkv && !rough && match_headgroup_attention(source, i, consumers))
        {
            const std::string x_blob = source[i].inputs[0];
            const std::string cos_blob = source[i + 13].inputs[1];
            const std::string sin_blob = source[i + 13].inputs[2];
            const std::string out_blob = source[i + 20].outputs[0];
            const std::string hg_name = source[i + 18].name + "_hg";

            auto emit_weight_holder = [&](MemoryNode&& holder, const char* tag) -> size_t
            {
                const std::string din = hg_name + "_" + tag + "_in";
                const std::string dout = hg_name + "_" + tag + "_out";
                append_node(graph, { "Input", din, {}, { din }, {}, {} });
                holder.inputs = { din };
                holder.outputs = { dout };
                const size_t idx = graph.nodes.size();
                append_node(graph, std::move(holder));
                return idx;
            };

            // Preserve exact .bin weight order: q_gemm, q_norm, k_gemm, k_norm, v_gemm
            const size_t q_gemm_idx = emit_weight_holder(std::move(source[i + 1]), "qg");
            const size_t q_norm_idx = emit_weight_holder(std::move(source[i + 3]), "qn");
            const size_t k_gemm_idx = emit_weight_holder(std::move(source[i + 5]), "kg");
            const size_t k_norm_idx = emit_weight_holder(std::move(source[i + 7]), "kn");
            const size_t v_gemm_idx = emit_weight_holder(std::move(source[i + 9]), "vg");

            append_node(graph, {
                "H3HeadGroupAttention",
                hg_name,
                { x_blob, cos_blob, sin_blob },
                { out_blob },
                {
                    { 0, std::to_string(q_gemm_idx) },
                    { 1, std::to_string(k_gemm_idx) },
                    { 2, std::to_string(v_gemm_idx) },
                    { 3, std::to_string(q_norm_idx) },
                    { 4, std::to_string(k_norm_idx) },
                    { 5, std::to_string(kDiTHeads) },
                },
                {}
            });
            i += 21;
            continue;
        }
        auto& node = source[i];
        if (tiled_attention(node))
            node.type = "H3AttentionTiles";
        size_t n = tiled_region_length(source, i);
        // The tile exposes only the last layer's outputs. Keep the original graph
        // if any intermediate result is also consumed outside the region.
        for (size_t j = 0; j + 1 < n; j++)
            for (const auto& output : source[i + j].outputs)
                if (consumers[output] != 1)
                    n = 0;
        if (n == 5 && headgroup_qkv && fusable_quant_ffn(source, i))
        {
            const std::string qffn_name = source[i].name + "_qffn";
            const std::string x_blob = source[i].inputs[0];
            const std::string out_blob = source[i + 4].outputs[0];

            auto emit_weight_holder = [&](MemoryNode&& holder, const char* tag) -> size_t
            {
                const std::string din = qffn_name + "_" + tag + "_in";
                const std::string dout = qffn_name + "_" + tag + "_out";
                append_node(graph, { "Input", din, {}, { din }, {}, {} });
                holder.inputs = { din };
                holder.outputs = { dout };
                const size_t idx = graph.nodes.size();
                append_node(graph, std::move(holder));
                return idx;
            };

            // Preserve exact .bin weight order: fc1, then fc2
            const size_t fc1_idx = emit_weight_holder(std::move(source[i]), "fc1");
            const size_t fc2_idx = emit_weight_holder(std::move(source[i + 4]), "fc2");

            append_node(graph, {
                "H3QuantFFN",
                qffn_name,
                { x_blob },
                { out_blob },
                {
                    { 0, std::to_string(fc1_idx) },
                    { 1, std::to_string(fc2_idx) },
                    { 2, std::to_string(kDiTFfnWidth) },
                    { 3, std::to_string(kDiTWidth) },
                },
                {}
            });
            i += n;
            continue;
        }
        if (n == 5 && ffn_rows > 0 && fusable_ffn(source, i))
        {
            const auto& down = source[i + 4];
            graph.ffn_down_layers.emplace(node.name, down.name);
            MemoryNode ffn { "H3FFN", node.name, node.inputs, down.outputs,
                { { 0, std::to_string(kDiTWidth) }, { 1, std::to_string(kDiTFfnWidth) },
                    { 2, std::to_string(ffn_rows) }, { 7, std::to_string(keep_weights) } }, {} };
            if (!scaled_fp16)
                ffn.parameters[8] = "0";
            append_node(graph, std::move(ffn));
            i += n;
            continue;
        }
        if (!n)
        {
            append_node(graph, std::move(source[i++]));
            continue;
        }

        // Leave the original layers in weight-file order. Each tile extractor
        // binds their private inputs and evaluates only this region of the net.
        auto& first = source[i];
        auto& last = source[i + n - 1];
        MemoryNode tile { "H3TransformerTiles", first.name + "_tiles", first.inputs, last.outputs, { }, { } };
        for (size_t j = 0; j < first.inputs.size(); j++)
        {
            first.inputs[j] = tile_input_name(tile.name, j);
            append_node(graph, { "Input", first.inputs[j], { }, { first.inputs[j] }, { }, { } });
        }
        for (size_t j = 0; j < last.outputs.size(); j++)
            last.outputs[j] = tile_output_name(tile.name, j);
        for (size_t j = 0; j < n; j++)
            append_node(graph, std::move(source[i++]));
        append_node(graph, std::move(tile));
    }

    if (pack_kv)
        pack_attention_inputs(graph);
}

std::string graph_param(const MemoryGraph& graph)
{
    std::ostringstream out;
    out << "7767517\n" << graph.nodes.size() << ' ' << graph.producers.size() << '\n';
    for (const auto& node : graph.nodes)
    {
        out << node.type << ' ' << node.name << ' ' << node.inputs.size() << ' ' << node.outputs.size();
        for (const auto& input : node.inputs)
            out << ' ' << input;
        for (const auto& output : node.outputs)
            out << ' ' << output;
        for (const auto& [id, value] : node.parameters)
        {
            out << ' ' << id << '=';
            if (node.quoted_parameters.count(id))
                out << '"' << value << '"';
            else
                out << value;
        }
        out << '\n';
    }
    return out.str();
}
}
