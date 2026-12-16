#!/usr/bin/env python3
"""Inspect an MMAD v1 adapter container (stdlib only).

    mmad_dump.py state.mmad          # summary
    mmad_dump.py state.mmad --tensors
    mmad_dump.py lora.mmad --check   # verify header/record CRCs and content hash
    mmad_dump.py lora.mmad --values  # print the first tensor's decoded values
"""

import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import adapter_format as af  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("path")
    ap.add_argument("--tensors", action="store_true",
                    help="print one line per tensor record")
    ap.add_argument("--check", action="store_true",
                    help="verify every tensor CRC and the content_fnv64 metadata")
    ap.add_argument("--values", action="store_true",
                    help="print decoded values of each tensor (truncated to 16)")
    args = ap.parse_args(argv)
    try:
        a = af.read_adapter(args.path, check_crcs=args.check,
                            check_content=args.check)
    except (ValueError, OSError) as e:
        print("mmad_dump: %s: %s" % (args.path, e), file=sys.stderr)
        return 1
    h, g = a["header"], a["geometry"]
    print("file        %s  %d B" % (args.path, os.path.getsize(args.path)))
    print("version     %d   adapter_type %d (%s)   header %d B" %
          (h["version"], h["adapter_type"],
           af.ADAPTER_TYPE_NAMES[h["adapter_type"]], h["header_size"]))
    print("sections    meta %d+%d   data %d   tensors %d   size field ok" %
          (h["meta_offset"], h["meta_size"], h["data_offset"], h["n_tensors"]))
    crc = h["header_crc"]
    print("header crc  0x%08x (%s)" %
          (crc, "absent" if crc == 0 else "ok"))
    print("name        %s" % a["name"])
    print("base model  %s" % a["base_model"])
    print("content     fnv64 0x%016x" % a["content_fnv64"])
    print("target      arch %d (%s) dim %d hidden %d layers %d heads %d "
          "kv_heads %d head_size %d" %
          (g["target_arch"], af.TARGET_ARCH_NAMES[g["target_arch"]],
           g["dim"], g["hidden"], g["layers"], g["heads"],
           g["kv_heads"], g["head_size"]))
    if a["adapter_type"] == af.ADAPTER_TYPE_RWKV_STATE:
        sm = a["rwkv_meta"]
        print("rwkv state  dtype %s flags 0x%x (wkv=%s shift=%s)" %
              (af.DTYPE_NAMES.get(sm["state_dtype"], sm["state_dtype"]),
               sm["state_flags"],
               bool(sm["state_flags"] & af.STATE_FLAG_WKV),
               bool(sm["state_flags"] & af.STATE_FLAG_SHIFT)))
    else:
        lm = a["lora_meta"]
        print("lora meta   default_r %d dtype %s flags 0x%x (rslora=%s) "
              "default_alpha %g modules %d" %
              (lm["default_r"],
               af.DTYPE_NAMES.get(lm["lora_dtype"], lm["lora_dtype"]),
               lm["flags"], lm["rslora"], lm["default_alpha"],
               len(a["modules"])))
        for i, m in enumerate(a["modules"]):
            print("  module %d  layer %d %-10s rank %d scale %.6g" %
                  (i, m["layer"], af.LORA_TARGETS.get(m["target_id"], "?"),
                   m["rank"], m["scale"]))
    if args.tensors or args.check or args.values:
        for i, t in enumerate(a["tensors"]):
            print("  tensor %3d kind 0x%02x %-12s dtype %-3s %dx%d "
                  "off %d bytes %d scale %g crc 0x%08x" %
                  (i, t["kind"], af.TENSOR_KIND_NAMES.get(t["kind"], "?"),
                   af.DTYPE_NAMES.get(t["dtype"], "?"), t["rows"], t["cols"],
                   t["off"], t["bytes"], t["scale"], t["crc"]))
            if args.values:
                vals = af.decode_values(t["dtype"], t["payload"], t["scale"])
                show = ["%.6g" % v for v in vals[:16]]
                print("    values [%s%s]" % (" ".join(show),
                                             " ..." if len(vals) > 16 else ""))
    if args.check:
        print("check       ok (%d tensor(s) CRC + content_fnv64 verified)" %
              len(a["tensors"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
