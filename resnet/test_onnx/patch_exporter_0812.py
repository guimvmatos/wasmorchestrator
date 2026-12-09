# 08/12: fusões 25 (Conv[+BN]+SiLU) e 26 (Add+Relu) no onnx_to_dfg.py.
import sys
p_in, p_out = sys.argv[1], sys.argv[2]
s = open(p_in).read()
def sub1(old, new):
    global s
    assert s.count(old) == 1, ("trecho não encontrado/ambíguo", old[:80])
    s = s.replace(old, new)

sub1('''FUSED_KERNEL_TYPES = {"silu": SILU_KERNEL_TYPE, "convbn": CONVBN_KERNEL_TYPE,
                      "convbnrelu": CONVBNRELU_KERNEL_TYPE}
FUSE_CONV_BN = True   # --no-fuse-conv-bn desliga''',
'''# 08/12: Conv(+BN)+SiLU (25) e Add+Relu (26).
CONVBNSILU_KERNEL_TYPE = 25
ADDRELU_KERNEL_TYPE = 26
FUSED_KERNEL_TYPES = {"silu": SILU_KERNEL_TYPE, "convbn": CONVBN_KERNEL_TYPE,
                      "convbnrelu": CONVBNRELU_KERNEL_TYPE,
                      "convsilu": CONVBNSILU_KERNEL_TYPE, "convbnsilu": CONVBNSILU_KERNEL_TYPE,
                      "addrelu": ADDRELU_KERNEL_TYPE}
FUSE_CONV_BN = True   # --no-fuse-conv-bn desliga (e desliga também as de 08/12)
FUSE_NEW = True       # 08/12: --no-fuse-new desliga só as fusões 25/26''')

sub1('''def entry_output_node(entry):''', '''def try_fuse_conv_silu_add_relu(entries, graph_output_names, initializers):
    """
    08/12: roda depois do try_fuse_conv_bn_relu, sobre a lista que ele devolve.
      ("raw", Conv)    -> ("silu", sig, mul)  vira ("convsilu", conv, sig, mul)        -> 25
      ("convbn", c, bn) -> ("silu", sig, mul) vira ("convbnsilu", c, bn, sig, mul)     -> 25
      ("raw", Add) -> ("raw", Relu)           vira ("addrelu", add, relu)              -> 26
    Mesmos critérios dos outros: a saída intermediária tem UM consumidor (a
    entrada seguinte), não é saída do grafo, e o SiLU usa essa saída como x.
    O Add só funde quando os dois inputs são tensores (resíduo), nunca com
    constante.
    """
    output_to_consumers = {}
    for idx, entry in enumerate(entries):
        for n in entry[1:]:
            for inp in n.input:
                output_to_consumers.setdefault(inp, []).append(idx)

    def single_consumer(tensor):
        if tensor in graph_output_names:
            return None
        consumers = set(output_to_consumers.get(tensor, []))
        if len(consumers) != 1:
            return None
        return next(iter(consumers))

    absorbed = set()
    fused_at = {}
    for idx, entry in enumerate(entries):
        if idx in absorbed:
            continue
        kind = entry[0]
        head = entry[1]
        if (kind == "raw" and head.op_type == "Conv") or kind == "convbn":
            out = entry_output_node(entry).output[0]
            cidx = single_consumer(out)
            if cidx is None or cidx in absorbed:
                continue
            centry = entries[cidx]
            if centry[0] != "silu" or centry[1].input[0] != out:
                continue
            if kind == "raw":
                fused_at[idx] = ("convsilu", head, centry[1], centry[2])
            else:
                fused_at[idx] = ("convbnsilu", head, entry[2], centry[1], centry[2])
            absorbed.add(cidx)
        elif kind == "raw" and head.op_type == "Add":
            if len(head.input) < 2 or head.input[0] in initializers or head.input[1] in initializers:
                continue
            out = head.output[0]
            cidx = single_consumer(out)
            if cidx is None or cidx in absorbed:
                continue
            centry = entries[cidx]
            if centry[0] != "raw" or centry[1].op_type != "Relu" or centry[1].input[0] != out:
                continue
            fused_at[idx] = ("addrelu", head, centry[1])
            absorbed.add(cidx)

    result = []
    for idx, entry in enumerate(entries):
        if idx in fused_at:
            result.append(fused_at[idx])
        elif idx in absorbed:
            continue
        else:
            result.append(entry)
    return result


def entry_output_node(entry):''')

sub1('''        print(f"[FUSAO] Conv+BN (23): {n23} | Conv+BN+Relu (24): {n24}")
''', '''        print(f"[FUSAO] Conv+BN (23): {n23} | Conv+BN+Relu (24): {n24}")
        if FUSE_NEW:
            fused_nodes = try_fuse_conv_silu_add_relu(fused_nodes, graph_output_names, initializers)
            n25 = sum(1 for e in fused_nodes if e[0] in ("convsilu", "convbnsilu"))
            n26 = sum(1 for e in fused_nodes if e[0] == "addrelu")
            print(f"[FUSAO] Conv(+BN)+SiLU (25): {n25} | Add+Relu (26): {n26}")
''')

sub1('''        if entry[0] in ("convbn", "convbnrelu"):
            conv_node, bn_node = entry[1], entry[2]''',
'''        if entry[0] in ("convbn", "convbnrelu", "convsilu", "convbnsilu"):
            conv_node = entry[1]
            bn_node = entry[2] if entry[0] in ("convbn", "convbnrelu", "convbnsilu") else None''')

sub1('''        elif entry[0] == "silu":
            _, sigmoid_node, mul_node = entry''',
'''        elif entry[0] == "addrelu":
            # 08/12: Add (tensor x tensor) + Relu. Saída = a do Relu.
            add_node, relu_node = entry[1], entry[2]
            kernel_type = ADDRELU_KERNEL_TYPE
            layer_name = relu_node.name if relu_node.name else f"addrelu_{step_id}"
            node = relu_node
            main_input_name = add_node.input[0]
        elif entry[0] == "silu":
            _, sigmoid_node, mul_node = entry''')

sub1('''        if kernel_type in (CONVBN_KERNEL_TYPE, CONVBNRELU_KERNEL_TYPE):
            params = conv_params(conv_node, initializers, weights_dir, c_in, h_in, w_in)
            params.update(bn_weight_params(bn_node, initializers, weights_dir))
            params["fused_layers"] = [n.name for n in entry[1:]]
''', '''        if kernel_type in (CONVBN_KERNEL_TYPE, CONVBNRELU_KERNEL_TYPE, CONVBNSILU_KERNEL_TYPE):
            params = conv_params(conv_node, initializers, weights_dir, c_in, h_in, w_in)
            if bn_node is not None:
                params.update(bn_weight_params(bn_node, initializers, weights_dir))
            else:
                # 08/12: Conv+SiLU sem BN (YOLO, BN já dobrado no peso): o
                # kernel 25 usa a = 1, b = bias quando scale vem vazio.
                params.update({"scale_path": "", "beta_path": "", "mean_path": "",
                               "var_path": "", "epsilon": 1e-5})
            params["fused_layers"] = [n.name for n in entry[1:]]

        elif kernel_type == ADDRELU_KERNEL_TYPE:  # 08/12: Add+Relu (resíduo)
            params = {"fused_layers": [n.name for n in entry[1:]]}
''')

sub1('''    parser.add_argument("--name", type=str, default="",''',
'''    parser.add_argument("--no-fuse-new", action="store_true",
                        help="08/12: não fundir Conv(+BN)+SiLU (25) nem Add+Relu (26) (gera o DFG fundido de 07/12, só 23/24)")
    parser.add_argument("--name", type=str, default="",''')
sub1('''    FUSE_CONV_BN = not args.no_fuse_conv_bn
''', '''    FUSE_CONV_BN = not args.no_fuse_conv_bn
    FUSE_NEW = not args.no_fuse_new
''')
open(p_out, "w").write(s)
print("ok", p_out)
