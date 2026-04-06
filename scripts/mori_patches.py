#!/usr/bin/env python3
"""
Auto-apply MoRI patches for EP8+DPA on ionic NICs.

Patches:
  1. CQE opcode fix: ionic driver misreports failed WRITE CQEs as SEND.
     Without this fix, transfer status is never updated → decode hangs.
  2. Session pre-warming: create all sessions upfront during peer registration
     instead of lazily during first batch_write. Reduces first-transfer latency 4x
     by separating ibv_reg_mr from ibv_post_send.
  3. Cross-subnet fix: ionic only supports same-subnet RDMA. In disagg mode,
     the responder (decode) must select a NIC on the same subnet as the
     initiator's GID, not just by PCI topology. Adds SearchBySubnet() and
     uses it in the RegEndpoint handler.

Run inside the container:
    python3 /tmp/mori_patches.py
"""

import os
import subprocess
import sys

BACKEND_CPP = "/sgl-workspace/mori/src/io/rdma/backend_impl.cpp"
BACKEND_HPP = "/sgl-workspace/mori/src/io/rdma/backend_impl.hpp"
CONN_PY = "/sgl-workspace/sglang/python/sglang/srt/disaggregation/mori/conn.py"
BUILD_DIR = "/sgl-workspace/mori/build"
LIB_DST = "/sgl-workspace/mori/python/mori/libmori_io.so"

applied = []


def patch_cqe_opcode():
    """Fix ionic CQE misreport: failed WRITE shows opcode=SEND."""
    if not os.path.exists(BACKEND_CPP):
        return

    code = open(BACKEND_CPP).read()
    if "CQE opcode mismatch" in code:
        applied.append("CQE-opcode (already applied)")
        return

    old = (
        '} else if (wc[i].opcode == IBV_WC_SEND) {\n'
        '        uint64_t id = wc[i].wr_id;\n'
        '        if (wc[i].status != IBV_WC_SUCCESS) {\n'
        '          MORI_IO_ERROR("NotifManager receive send cqe failed for wr_id {} status {}: {}", id,\n'
        '                        wc[i].status, ibv_wc_status_str(wc[i].status));\n'
        '        }\n'
        '      } else {'
    )
    new = (
        '} else if (wc[i].opcode == IBV_WC_SEND) {\n'
        '        uint64_t id = wc[i].wr_id;\n'
        '        if (wc[i].status != IBV_WC_SUCCESS) {\n'
        '          if (id > 0x100000) {\n'
        '            // ionic driver bug: failed RDMA WRITE reported as SEND\n'
        '            MORI_IO_ERROR("CQE opcode mismatch: wr_id={} looks like WRITE but opcode=SEND, status={}: {}",\n'
        '                          id, wc[i].status, ibv_wc_status_str(wc[i].status));\n'
        '            CqCallbackMessage* msg = reinterpret_cast<CqCallbackMessage*>(id);\n'
        '            TransferStatus* statusPtr = msg->meta->status;\n'
        '            if (statusPtr != nullptr) {\n'
        '              statusPtr->Update(StatusCode::ERR_RDMA_OP, ibv_wc_status_str(wc[i].status));\n'
        '              msg->meta->status = nullptr;\n'
        '            }\n'
        '          } else {\n'
        '            MORI_IO_ERROR("NotifManager receive send cqe failed for wr_id {} status {}: {}", id,\n'
        '                          wc[i].status, ibv_wc_status_str(wc[i].status));\n'
        '          }\n'
        '        }\n'
        '      } else {'
    )

    if old in code:
        code = code.replace(old, new)
        open(BACKEND_CPP, "w").write(code)
        applied.append("CQE-opcode (patched)")
    else:
        applied.append("CQE-opcode (source mismatch, skipped)")


def rebuild_mori():
    """Rebuild libmori_io.so after C++ patches."""
    if not any("patched" in a for a in applied):
        return
    if not os.path.isdir(BUILD_DIR):
        applied.append("rebuild (no build dir, skipped)")
        return
    r = subprocess.run(
        ["cmake", "--build", ".", "--target", "mori_io", f"-j{os.cpu_count()}"],
        cwd=BUILD_DIR, capture_output=True, text=True,
    )
    if r.returncode == 0:
        src = os.path.join(BUILD_DIR, "src/io/libmori_io.so")
        if os.path.exists(src) and os.path.exists(os.path.dirname(LIB_DST)):
            subprocess.run(["cp", src, LIB_DST])
            applied.append("rebuild (ok)")
        else:
            applied.append("rebuild (so not found)")
    else:
        applied.append(f"rebuild (FAILED: {r.stderr[-200:]})")


def patch_session_prewarm():
    """Add session pre-warming to _add_remote_peer in conn.py."""
    if not os.path.exists(CONN_PY):
        return

    code = open(CONN_PY).read()
    if "Pre-warm sessions" in code:
        applied.append("session-prewarm (already applied)")
        return

    marker = "self.engine.register_remote_engine(register_info.engine_desc)\n        self.decode_kv_args_table[engine_key] = register_info"
    if marker not in code:
        applied.append("session-prewarm (marker not found, skipped)")
        return

    patch = (
        "self.engine.register_remote_engine(register_info.engine_desc)\n"
        "        self.decode_kv_args_table[engine_key] = register_info\n"
        "        # Pre-warm sessions: register all MRs upfront before real data transfer.\n"
        "        # Without this, 61 layers x 8 DP ranks trigger concurrent ibv_reg_mr\n"
        "        # on ionic, causing race conditions (remote access error).\n"
        "        try:\n"
        "            n_warm = min(len(self.kv_mem_descs), len(register_info.dst_kv_mem_descs))\n"
        "            for i in range(n_warm):\n"
        "                self.engine.create_session(self.kv_mem_descs[i],\n"
        "                                           register_info.dst_kv_mem_descs[i])\n"
        '            logger.info("Pre-warmed %d sessions for peer %s", n_warm, engine_key)\n'
        "        except Exception as e:\n"
        '            logger.warning("Session pre-warm failed for %s: %s", engine_key, e)'
    )

    code = code.replace(marker, patch)
    open(CONN_PY, "w").write(code)
    applied.append("session-prewarm (patched)")


def patch_cross_subnet():
    """Add subnet-aware NIC selection for ionic cross-subnet RDMA."""
    if not os.path.exists(BACKEND_CPP):
        return

    code = open(BACKEND_CPP).read()
    if "SearchBySubnet" in code:
        applied.append("cross-subnet (already applied)")
        return

    # --- Part 1: Add SearchBySubnet() method declaration to .hpp ---
    if os.path.exists(BACKEND_HPP):
        hdr = open(BACKEND_HPP).read()
        if "SearchBySubnet" not in hdr:
            hpp_old = "  std::vector<std::pair<int, int>> Search(TopoKey);"
            hpp_new = (
                "  std::vector<std::pair<int, int>> Search(TopoKey);\n"
                "  std::optional<int> SearchBySubnet(const uint8_t remoteGid[16]);"
            )
            if hpp_old in hdr:
                hdr = hdr.replace(hpp_old, hpp_new)
                open(BACKEND_HPP, "w").write(hdr)

    # --- Part 2: Add SearchBySubnet() method implementation ---
    search_impl = (
        'std::optional<int> RdmaManager::SearchBySubnet(const uint8_t remoteGid[16]) {\n'
        '  bool remoteIpv4 = true;\n'
        '  for (int i = 0; i < 10; ++i) {\n'
        '    if (remoteGid[i] != 0) { remoteIpv4 = false; break; }\n'
        '  }\n'
        '  if (!remoteIpv4 || remoteGid[10] != 0xff || remoteGid[11] != 0xff) {\n'
        '    return std::nullopt;\n'
        '  }\n'
        '  uint8_t targetSubnet = remoteGid[14];\n'
        '\n'
        '  for (int devIdx = 0; devIdx < static_cast<int>(availDevices.size()); ++devIdx) {\n'
        '    auto& [device, portId] = availDevices[devIdx];\n'
        '    ibv_context* ibCtx = device->GetIbvContext();\n'
        '    if (!ibCtx) continue;\n'
        '\n'
        '    const ibv_port_attr* pa = device->GetPortAttr(portId);\n'
        '    int gidTableLen = pa ? static_cast<int>(pa->gid_tbl_len) : 16;\n'
        '\n'
        '    for (int gidIdx = 0; gidIdx < gidTableLen; ++gidIdx) {\n'
        '      union ibv_gid gid{};\n'
        '      if (ibv_query_gid(ibCtx, portId, gidIdx, &gid) != 0) continue;\n'
        '\n'
        '      bool isIpv4 = true;\n'
        '      for (int j = 0; j < 10; ++j) {\n'
        '        if (gid.raw[j] != 0) { isIpv4 = false; break; }\n'
        '      }\n'
        '      if (isIpv4 && gid.raw[10] == 0xff && gid.raw[11] == 0xff &&\n'
        '          gid.raw[14] == targetSubnet) {\n'
        '        MORI_IO_INFO("SearchBySubnet: dev {} ({}) GID[{}] matches remote subnet {}",\n'
        '                     devIdx, device->Name(), gidIdx, targetSubnet);\n'
        '        return devIdx;\n'
        '      }\n'
        '    }\n'
        '  }\n'
        '\n'
        '  MORI_IO_WARN("SearchBySubnet: no local device matches remote subnet {}", targetSubnet);\n'
        '  return std::nullopt;\n'
        '}\n'
        '\n'
    )

    insert_marker = "/* ----------------------------------- Local Memory Management"
    if insert_marker in code:
        code = code.replace(insert_marker, search_impl + insert_marker)
    else:
        applied.append("cross-subnet-impl (insert marker not found, skipped)")
        return

    # --- Part 3: Modify RegEndpoint handler to use SearchBySubnet ---
    reg_old = (
        "auto candidates = rdma->Search(msg.topo.remote);\n"
        "      assert(!candidates.empty());\n"
        "      int rdevId = msg.devId;\n"
        "      auto [devId, weight] = candidates[0];\n"
        "      application::RdmaEndpoint lep = rdma->CreateEndpoint(devId);"
    )
    reg_new = (
        "auto candidates = rdma->Search(msg.topo.remote);\n"
        "      assert(!candidates.empty());\n"
        "      int rdevId = msg.devId;\n"
        "      auto [devId, weight] = candidates[0];\n"
        "\n"
        "      // Prefer a local NIC on the same subnet as the initiator (ionic requirement).\n"
        "      auto subnetDev = rdma->SearchBySubnet(msg.eph.eth.gid);\n"
        "      if (subnetDev.has_value() && *subnetDev != devId) {\n"
        '        MORI_IO_INFO("RegEndpoint: subnet-match override dev {} -> {} for remote engine {}",\n'
        "                     devId, *subnetDev, msg.ekey);\n"
        "        devId = *subnetDev;\n"
        "      }\n"
        "\n"
        "      application::RdmaEndpoint lep = rdma->CreateEndpoint(devId);"
    )

    if reg_old in code:
        code = code.replace(reg_old, reg_new)
        open(BACKEND_CPP, "w").write(code)
        applied.append("cross-subnet (patched)")
    else:
        applied.append("cross-subnet-regep (RegEndpoint marker not found, skipped)")


if __name__ == "__main__":
    patch_cqe_opcode()
    patch_cross_subnet()
    rebuild_mori()
    patch_session_prewarm()
    print(f"mori_patches: {', '.join(applied)}")
    sys.exit(0)
