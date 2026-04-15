#!/usr/bin/env bash
# Reusable preflight checks for MoRI RDMA disaggregated benchmarks on MI355X.
#
# Validates: SSH, Docker, GPU count+memory, ionic (devices/ports/libionic),
# NFS model mount, management IP, and cross-node reachability.
#
# Fabric autodetect:
#   - IPv4 fabric: ionic ports have 192.168.x.x addresses (classic setup).
#     Check 6 verifies 8/8 IPv4 and auto-fixes via setup_ionic_network.sh.
#   - IPv6-only AINIC fabric (e.g. deepep-a66): GID[1] is a ULA (fd**:),
#     no IPv4 needed. Validated 2026-04-15 chi2811↔chi2815: 339-349 Gb/s
#     single-QP RoCEv2, both same-subnet and cross-subnet, zero IPv4 config.
#     Check 6 passes as "IPv6-only mode". setup_ionic_network.sh is NOT run
#     (would pollute ionic ports with stale 192.168.x.x derived from ULA bytes).
#
# Usage (standalone):
#   DOCKER_IMG=amdprimus/dynamo-rocm-sglang:latest \
#   MODEL_HOST=/mnt/vast/john/huggingface \
#   bash preflight_check.sh chi2863 chi2870 chi2900
#
# Usage (sourced by other scripts):
#   source "$(dirname "$0")/preflight_check.sh"
#   run_preflight chi2863 chi2870 chi2900
#
# All checks are ERROR (exit 1) except cross-node ping (WARN).

PREFLIGHT_SSH="${PREFLIGHT_SSH:-ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10}"
PREFLIGHT_DOCKER_IMG="${DOCKER_IMG:-amdprimus/dynamo-rocm-sglang:latest}"
PREFLIGHT_MODEL_HOST="${MODEL_HOST:-/mnt/vast/john/huggingface}"
PREFLIGHT_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PREFLIGHT_DOCKER_USER="${DOCKER_USER:-}"
PREFLIGHT_DOCKER_PASS="${DOCKER_PASS:-}"

_pf_count_ionic_ipv4() {
    local node=$1
    $PREFLIGHT_SSH "$node" "
        c=0
        for i in 0 1 2 3 4 5 6 7; do
            f=\$(ls /sys/class/infiniband/ionic_\$i/device/net/ 2>/dev/null | head -1)
            [ -z \"\$f\" ] && continue
            ip addr show \$f 2>/dev/null | grep -q 'inet 192.168' && ((c++))
        done
        echo \$c
    " 2>/dev/null || echo 0
}

# Detect IPv6-only AINIC fabric. Returns "yes" if ionic_0 GID[1] is an
# IPv6 ULA/link-local (non-zero first hextet other than 0000), meaning
# RoCE v2 works natively over IPv6 without any IPv4 assignment.
_pf_is_ipv6_only_fabric() {
    local node=$1
    $PREFLIGHT_SSH "$node" "
        gid=\$(cat /sys/class/infiniband/ionic_0/ports/1/gids/1 2>/dev/null)
        # IPv4-mapped GIDs start with 0000:0000:0000:0000:0000:ffff:...
        # IPv6 ULA starts with fd**, link-local with fe80. Anything with
        # a non-zero first hextet that is not 'ffff' embedded means IPv6.
        first=\$(echo \"\$gid\" | cut -d: -f1)
        case \"\$first\" in
            fd*|fe*|fc*) echo yes ;;
            *) echo no ;;
        esac
    " 2>/dev/null || echo no
}

_pf_get_mgmt_ip() {
    $PREFLIGHT_SSH "$1" "ip route get 1.1.1.1 2>/dev/null | awk '/src/ {print \$7}'" 2>/dev/null
}

run_preflight() {
    local nodes=("$@")
    if [[ ${#nodes[@]} -eq 0 ]]; then
        echo "ERROR: run_preflight requires node list as arguments"
        return 1
    fi

    echo ""
    echo "╔═══════════════════════════════════════════════════════════╗"
    echo "║  PREFLIGHT CHECKS                                        ║"
    echo "╚═══════════════════════════════════════════════════════════╝"

    local PREFLIGHT_FAIL=0

    for node in "${nodes[@]}"; do
        echo ""
        echo "--- Checking $node ---"
        local FAIL=0

        # 1. SSH connectivity
        if ! $PREFLIGHT_SSH "$node" "echo ok" &>/dev/null; then
            echo "  [FAIL] SSH unreachable"
            PREFLIGHT_FAIL=1; continue
        fi
        echo "  [OK]   SSH"

        # 2. Docker daemon + image
        local DOCKER_OK
        DOCKER_OK=$($PREFLIGHT_SSH "$node" "docker info >/dev/null 2>&1 && echo yes || echo no" 2>/dev/null)
        if [[ "$DOCKER_OK" != "yes" ]]; then
            echo "  [FAIL] Docker daemon not running"
            FAIL=1
        else
            echo "  [OK]   Docker daemon"
        fi

        local IMG_EXISTS
        IMG_EXISTS=$($PREFLIGHT_SSH "$node" "docker images -q $PREFLIGHT_DOCKER_IMG 2>/dev/null | head -1" 2>/dev/null)
        if [[ -z "$IMG_EXISTS" ]]; then
            echo "  [FIX]  Image not found, pulling $PREFLIGHT_DOCKER_IMG..."
            local login_cmd=""
            if [[ -n "$PREFLIGHT_DOCKER_USER" && -n "$PREFLIGHT_DOCKER_PASS" ]]; then
                login_cmd="docker login -u $PREFLIGHT_DOCKER_USER -p $PREFLIGHT_DOCKER_PASS 2>/dev/null;"
            fi
            $PREFLIGHT_SSH "$node" "${login_cmd} docker pull $PREFLIGHT_DOCKER_IMG 2>/dev/null | tail -1" 2>/dev/null
            IMG_EXISTS=$($PREFLIGHT_SSH "$node" "docker images -q $PREFLIGHT_DOCKER_IMG 2>/dev/null | head -1" 2>/dev/null)
            if [[ -z "$IMG_EXISTS" ]]; then
                echo "  [FAIL] Failed to pull image"
                FAIL=1
            else
                echo "  [OK]   Image pulled"
            fi
        else
            echo "  [OK]   Docker image"
        fi

        # 3. GPU count
        local GPU_COUNT
        GPU_COUNT=$($PREFLIGHT_SSH "$node" "rocm-smi --showuse --csv 2>/dev/null | grep -c 'card'" 2>/dev/null || echo 0)
        if [[ "$GPU_COUNT" -lt 8 ]]; then
            echo "  [FAIL] Only $GPU_COUNT GPUs visible (need 8)"
            FAIL=1
        else
            echo "  [OK]   $GPU_COUNT GPUs"
        fi

        # 4. GPU VRAM — must be <8GB total, otherwise kill all containers+processes
        local GPU_MEM
        GPU_MEM=$($PREFLIGHT_SSH "$node" "rocm-smi --showmeminfo vram --csv 2>/dev/null | awk -F, 'NR>1{u+=\$3} END{printf \"%.0f\", u/1073741824}'" 2>/dev/null || echo 0)
        if [[ "$GPU_MEM" -gt 8 ]]; then
            echo "  [FIX]  ${GPU_MEM}GB GPU VRAM in use — killing all containers and GPU processes..."
            $PREFLIGHT_SSH "$node" "docker ps -q | xargs -r docker rm -f 2>/dev/null; \
                rocm-smi --showpids 2>/dev/null | awk 'NR>3 && \$1+0>0{print \$1}' | xargs -r kill -9 2>/dev/null" 2>/dev/null
            sleep 5
            GPU_MEM=$($PREFLIGHT_SSH "$node" "rocm-smi --showmeminfo vram --csv 2>/dev/null | awk -F, 'NR>1{u+=\$3} END{printf \"%.0f\", u/1073741824}'" 2>/dev/null || echo 0)
            if [[ "$GPU_MEM" -gt 8 ]]; then
                echo "  [FAIL] Still ${GPU_MEM}GB after cleanup"
                FAIL=1
            else
                echo "  [OK]   GPU VRAM freed (${GPU_MEM}GB)"
            fi
        else
            echo "  [OK]   GPU VRAM clean (${GPU_MEM}GB)"
        fi

        # 5. Ionic IB devices (8 required, all PORT_ACTIVE)
        local IB_COUNT
        IB_COUNT=$($PREFLIGHT_SSH "$node" "ls -d /sys/class/infiniband/ionic_* 2>/dev/null | wc -l" 2>/dev/null || echo 0)
        if [[ "$IB_COUNT" -lt 8 ]]; then
            echo "  [FAIL] Only $IB_COUNT ionic IB devices (need 8)"
            FAIL=1
        else
            local IB_ACTIVE
            IB_ACTIVE=$($PREFLIGHT_SSH "$node" "ibv_devinfo 2>/dev/null | grep -c 'PORT_ACTIVE'" 2>/dev/null || echo 0)
            if [[ "$IB_ACTIVE" -lt 8 ]]; then
                echo "  [FAIL] $IB_COUNT ionic devices but only $IB_ACTIVE PORT_ACTIVE"
                FAIL=1
            else
                echo "  [OK]   $IB_COUNT ionic ($IB_ACTIVE PORT_ACTIVE)"
            fi
        fi

        # 6. Ionic L3 config — IPv6-only fabric uses ULA GIDs natively
        #    (no IPv4 needed); IPv4 fabric needs 8/8 192.168.x.x addresses.
        local IPV6_ONLY
        IPV6_ONLY=$(_pf_is_ipv6_only_fabric "$node")
        if [[ "$IPV6_ONLY" == "yes" ]]; then
            local ULA
            ULA=$($PREFLIGHT_SSH "$node" "cat /sys/class/infiniband/ionic_0/ports/1/gids/1 2>/dev/null | cut -d: -f1-4" 2>/dev/null)
            echo "  [OK]   Ionic IPv6-only fabric (GID[1] ULA ${ULA}::/64)"
        else
            local IONIC_IPS
            IONIC_IPS=$(_pf_count_ionic_ipv4 "$node")
            if [[ "$IONIC_IPS" -lt 8 ]]; then
                echo "  [FIX]  Only $IONIC_IPS/8 ionic IPv4, running setup_ionic_network.sh..."
                $PREFLIGHT_SSH "$node" "bash ${PREFLIGHT_SCRIPT_DIR}/setup_ionic_network.sh" 2>/dev/null
                sleep 2
                IONIC_IPS=$(_pf_count_ionic_ipv4 "$node")
                if [[ "$IONIC_IPS" -lt 8 ]]; then
                    echo "  [FAIL] Still $IONIC_IPS/8 ionic IPv4 after auto-fix — MoRI RDMA will crash"
                    FAIL=1
                else
                    echo "  [OK]   Ionic IPv4 fixed ($IONIC_IPS/8)"
                fi
            else
                echo "  [OK]   Ionic IPv4 ($IONIC_IPS/8)"
            fi
        fi

        # 7. libionic.so on host
        local LIBIONIC
        LIBIONIC=$($PREFLIGHT_SSH "$node" "ls /usr/lib/x86_64-linux-gnu/libionic.so.1.1.* 2>/dev/null | head -1" 2>/dev/null)
        if [[ -z "$LIBIONIC" ]]; then
            echo "  [FAIL] libionic.so not found on host"
            FAIL=1
        else
            echo "  [OK]   libionic $(basename "$LIBIONIC")"
        fi

        # 8. NFS/vast model mount
        local MODEL_OK
        MODEL_OK=$($PREFLIGHT_SSH "$node" "test -f ${PREFLIGHT_MODEL_HOST}/DeepSeek-R1-0528/config.json && echo Y || echo N" 2>/dev/null)
        if [[ "$MODEL_OK" != "Y" ]]; then
            echo "  [FAIL] NFS/vast mount missing — ${PREFLIGHT_MODEL_HOST}/DeepSeek-R1-0528 not accessible"
            FAIL=1
        else
            echo "  [OK]   NFS/vast model mount"
        fi

        # 8b. VAST workspace mount (scripts, configs, results all live here)
        local WS_PATH="${PREFLIGHT_WORKSPACE:-/mnt/vast/john/rocm-dynamo}"
        local WS_OK
        WS_OK=$($PREFLIGHT_SSH "$node" "test -d ${WS_PATH}/dynamo && echo Y || echo N" 2>/dev/null)
        if [[ "$WS_OK" != "Y" ]]; then
            echo "  [FAIL] VAST workspace not mounted — ${WS_PATH}/dynamo not found (container -v bind will be empty)"
            FAIL=1
        else
            echo "  [OK]   VAST workspace mount (${WS_PATH})"
        fi

        # 9. Management IP — must not be ionic 192.168.x.x
        local MGMT_IP
        MGMT_IP=$(_pf_get_mgmt_ip "$node")
        if [[ -z "$MGMT_IP" ]]; then
            echo "  [FAIL] Cannot determine management IP"
            FAIL=1
        elif [[ "$MGMT_IP" == 192.168.* ]]; then
            echo "  [FAIL] Management IP is ionic address ($MGMT_IP) — MoRI bootstrap will fail"
            FAIL=1
        else
            echo "  [OK]   Management IP $MGMT_IP"
        fi

        # 10. Cross-node ping (WARN only — some clusters block ICMP)
        for peer in "${nodes[@]}"; do
            if [[ "$peer" != "$node" ]]; then
                local PING_OK
                PING_OK=$($PREFLIGHT_SSH "$node" "ping -c1 -W2 $peer >/dev/null 2>&1 && echo ok || echo fail" 2>/dev/null)
                if [[ "$PING_OK" != "ok" ]]; then
                    echo "  [WARN] Cannot ping $peer"
                fi
            fi
        done

        if [[ "$FAIL" -gt 0 ]]; then
            PREFLIGHT_FAIL=1
            echo "  >>> $node FAILED <<<"
        else
            echo "  >>> $node PASSED"
        fi
    done

    # 11. Cross-node ionic subnet match
    #
    # On the IPv4 fabric, matching GID subnet sets meant "same leaf switch"
    # and non-matching pairs reliably failed RDMA (Layer 8 in ionic-rdma-fixes.md).
    # On the IPv6-only AINIC fabric (e.g. deepep-a66), cross-subnet RoCEv2
    # works at full line rate regardless of subnet overlap — validated
    # 2026-04-15 chi2811(014e)↔chi2868(0143): 339 Gb/s with zero subnet
    # overlap. So on IPv6-only, a mismatch is INFO, not an error.
    if [[ ${#nodes[@]} -gt 1 ]]; then
        echo ""
        echo "--- Cross-node ionic subnet check ---"
        local ref_node="${nodes[0]}"
        local ref_ipv6
        ref_ipv6=$(_pf_is_ipv6_only_fabric "$ref_node")
        local ref_subnets
        ref_subnets=$($PREFLIGHT_SSH "$ref_node" "for i in 0 1 2 3 4 5 6 7; do cat /sys/class/infiniband/ionic_\$i/ports/1/gids/1 2>/dev/null | cut -d: -f4; done | sort" 2>/dev/null)
        local subnet_mismatch=0
        for peer in "${nodes[@]:1}"; do
            local peer_subnets
            peer_subnets=$($PREFLIGHT_SSH "$peer" "for i in 0 1 2 3 4 5 6 7; do cat /sys/class/infiniband/ionic_\$i/ports/1/gids/1 2>/dev/null | cut -d: -f4; done | sort" 2>/dev/null)
            if [[ "$ref_subnets" == "$peer_subnets" ]]; then
                echo "  [OK]   $ref_node <-> $peer: 8/8 GID subnets match (same leaf switch)"
            else
                local common
                common=$(comm -12 <(echo "$ref_subnets") <(echo "$peer_subnets") | wc -l)
                if [[ "$ref_ipv6" == "yes" ]]; then
                    echo "  [INFO] $ref_node <-> $peer: $common/8 GID subnets overlap (IPv6 fabric — cross-subnet RDMA is routed)"
                elif [[ "$common" -ge 4 ]]; then
                    echo "  [WARN] $ref_node <-> $peer: only $common/8 GID subnets match (partial fabric overlap)"
                else
                    echo "  [FAIL] $ref_node <-> $peer: only $common/8 GID subnets match — nodes likely on different switches"
                    subnet_mismatch=1
                fi
            fi
        done
        if [[ "$subnet_mismatch" -gt 0 ]]; then
            PREFLIGHT_FAIL=1
        fi
    fi

    echo ""
    if [[ "$PREFLIGHT_FAIL" -gt 0 ]]; then
        echo "╔═══════════════════════════════════════════════════════════╗"
        echo "║  PREFLIGHT FAILED — fix issues above or use other nodes  ║"
        echo "╚═══════════════════════════════════════════════════════════╝"
        return 1
    fi

    echo "╔═══════════════════════════════════════════════════════════╗"
    echo "║  ALL PREFLIGHT CHECKS PASSED                             ║"
    echo "╚═══════════════════════════════════════════════════════════╝"
    echo ""
    return 0
}

# Allow standalone execution: bash preflight_check.sh node1 node2 ...
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    if [[ $# -eq 0 ]]; then
        echo "Usage: bash $0 <node1> [node2] [node3] ..."
        echo "  Env vars: DOCKER_IMG, MODEL_HOST, DOCKER_USER, DOCKER_PASS"
        exit 1
    fi
    run_preflight "$@"
    exit $?
fi
