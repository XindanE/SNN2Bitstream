#!/usr/bin/env bash
# This file is part of SNN2Bitstream.
# Copyright (C) 2026 Xindan Zhang, Sorbonne Université, CNRS, LIP6

# SNN2Bitstream is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

# SNN2Bitstream is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.

# You should have received a copy of the GNU General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.

set -euo pipefail

# Xilinx flow (HLS, Vivado, Vitis) for all project types (config and custom route).
# Assumes the SW flow already generated code in backend_projects/<project_name>/cpp/.

usage() {
    cat <<EOF
Usage: $0 <project_name> [--device zcu104|pynq-z2]

Copies generated C++ from backend_projects/<project_name>/cpp/ to backend_projects/<project_name>/xilinx/src/
and runs Vitis HLS + Vivado + Vitis to generate bitstream and ELF.

Works for all project types (config-route and custom-route).
Prerequisite: SW flow must have generated C++ code in backend_projects/<project_name>/cpp/.

Arguments:
  project_name  Name of the project (matches backend_projects/<project_name>/cpp/)

Options:
  --device      Target board (default zcu104):
                  zcu104   AMD ZCU104, xczu7ev-ffvc1156-2-e, Cortex-A53; build in xilinx/ (bambu/)
                  pynq-z2  TUL PYNQ-Z2, xc7z020clg400-1, Cortex-A9; build in xilinx_pynqz2/ (bambu_pynqz2/)

Examples:
  $0 nmnist_fcn_SPQ
  $0 myproj_scnn --device pynq-z2
EOF
}

if [ "$#" -lt 1 ]; then
    usage
    exit 1
fi

PROJ_NAME=""
DEVICE="zcu104"
while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --device)
            [[ $# -ge 2 ]] || { echo "[Error] --device needs a value (zcu104 or pynq-z2)"; exit 1; }
            DEVICE="$2"; shift 2 ;;
        --device=*) DEVICE="${1#--device=}"; shift ;;
        -*) echo "[Error] unknown option: $1"; usage; exit 1 ;;
        *)
            [[ -z "$PROJ_NAME" ]] || { echo "[Error] more than one project name: $PROJ_NAME $1"; exit 1; }
            PROJ_NAME="$1"; shift ;;
    esac
done
[[ -n "$PROJ_NAME" ]] || { usage; exit 1; }

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT_DIR}/script/lib_flow.sh"

# SNN2B_OUTPUT_DIR selects the same project directory used by code generation.
PROJ_BASE="${SNN2B_OUTPUT_DIR:-backend_projects}"
[[ "$PROJ_BASE" = /* ]] || PROJ_BASE="${ROOT_DIR}/${PROJ_BASE}"
OUT_C_DIR="${PROJ_BASE}/${PROJ_NAME}/cpp"
HLS_TEMPLATE_DIR="${ROOT_DIR}/frontend/xilinx_templates"

# Board suffix used in generated Vivado project names. Set BOARD_TAG together with
# FPGA_PART / BOARD_MATCH to target a board other than the ZCU104
case "$DEVICE" in
    zcu104)
        BOARD_TAG="${BOARD_TAG:-zcu104}"
        VIVADO_TCL="vivado_build_inference_zcu104.tcl"
        BAMBU_VIVADO_TCL="build_block_design_bambu.tcl"
        STREAM_VIVADO_TCL="vivado_streaming_zcu104.tcl"
        VITIS_PROC="psu_cortexa53_0"
        XILINX_PROJ_DIR="${PROJ_BASE}/${PROJ_NAME}/xilinx"
        BAMBU_BUILD_DIR="${PROJ_BASE}/${PROJ_NAME}/bambu"
        ;;
    pynq-z2)
        BOARD_TAG="pynqz2"
        export FPGA_PART="xc7z020clg400-1"
        VIVADO_TCL="vivado_build_inference_pynq_z2.tcl"
        BAMBU_VIVADO_TCL="build_block_design_bambu_pynq_z2.tcl"
        STREAM_VIVADO_TCL="vivado_streaming_pynq_z2.tcl"
        VITIS_PROC="ps7_cortexa9_0"
        XILINX_PROJ_DIR="${PROJ_BASE}/${PROJ_NAME}/xilinx_${BOARD_TAG}"
        BAMBU_BUILD_DIR="${PROJ_BASE}/${PROJ_NAME}/bambu_${BOARD_TAG}"
        ;;
    *)
        echo "[Error] unknown --device '$DEVICE' (zcu104 or pynq-z2)"
        exit 1
        ;;
esac
export BOARD_TAG VITIS_PROC
XILINX_SRC_DIR="${XILINX_PROJ_DIR}/src"

require_tool() {
    command -v "$1" >/dev/null 2>&1 || {
        echo "[Error] required tool '$1' not found in PATH ($2)"
        exit 1
    }
}

require_xilinx_tools() {
    require_tool vitis_hls "Xilinx Vitis HLS 2020.2"
    require_tool vivado    "Xilinx Vivado 2020.2"
    require_tool xsct      "Xilinx Vitis (xsct)"
}

# Bambu backend
run_bambu_flow() {
    echo -e "\nDetected Bambu backend (run_bambu.sh found)"
    require_tool bambu  "PandA Bambu HLS"
    require_tool vivado "Xilinx Vivado 2020.2"
    require_tool xsct   "Xilinx Vitis (xsct)"
    mkdir -p "${BAMBU_BUILD_DIR}"
    cp -r "${OUT_C_DIR}"/. "${BAMBU_BUILD_DIR}/"
 
    cp "${ROOT_DIR}/tools/xinference_bambu.h" "${BAMBU_BUILD_DIR}/" 2>/dev/null || true
    if [[ "$DEVICE" != "zcu104" ]]; then
        cp "${HLS_TEMPLATE_DIR}/${BAMBU_VIVADO_TCL}" "${HLS_TEMPLATE_DIR}/run_vitis_bambu.tcl" "${BAMBU_BUILD_DIR}/"
        mkdir -p "${BAMBU_BUILD_DIR}/boards"
        cp "${HLS_TEMPLATE_DIR}"/boards/* "${BAMBU_BUILD_DIR}/boards/"
    fi
    cd "${BAMBU_BUILD_DIR}"

    echo -e "\n[1/3] Running Bambu HLS synthesis (can take a while for large models) ..."
    run_timed "Bambu HLS" bash run_bambu.sh

    echo -e "\n[2/3] Running Vivado block design (can take hours for large designs) ..."
    run_timed "Vivado" vivado -mode batch -source "${BAMBU_VIVADO_TCL}" -tclargs "${PROJ_NAME}"

    local XSA_FILE="${BAMBU_BUILD_DIR}/vivado_${PROJ_NAME}_${BOARD_TAG}/${PROJ_NAME}_${BOARD_TAG}.xsa"
    if [[ ! -f "$XSA_FILE" ]]; then
        fail_with_log "Vivado produced no XSA; the block design failed."
    fi

    echo -e "\n[3/3] Vitis (create ELF) ..."
    run_timed "Vitis" xsct run_vitis_bambu.tcl "${ROOT_DIR}/tools/main_sd.c"
    local ELF_FILE="${BAMBU_BUILD_DIR}/vitis_${PROJ_NAME}/SW_${PROJ_NAME}/Debug/SW_${PROJ_NAME}.elf"
    if [[ ! -s "$ELF_FILE" ]]; then
        fail_with_log "Vitis produced no ELF."
    fi

    echo ""
    echo "  Bambu Build Completed!"
    echo "Project: ${PROJ_NAME}"
    echo "Bitstream: ${BAMBU_BUILD_DIR}/vivado_${PROJ_NAME}_${BOARD_TAG}/${PROJ_NAME}_${BOARD_TAG}.runs/impl_1/design_1_wrapper.bit"
    echo "XSA: ${XSA_FILE}"
    echo "ELF: ${ELF_FILE}"
}

# Streaming backend
run_streaming_flow() {
    local SRC_STREAM_DIR="${OUT_C_DIR}/streaming"
    local STREAM_DIR="${XILINX_PROJ_DIR}/streaming"
    echo -e "\nDetected streaming backend (streaming/ found)"
    require_xilinx_tools

    echo -e "\n[0/3] Assembling xilinx streaming build tree ..."
    for sdir in "${SRC_STREAM_DIR}"/stage*/; do
        [ -d "$sdir" ] || continue
        local sname; sname=$(basename "$sdir")
        mkdir -p "${STREAM_DIR}/${sname}"
        cp "$sdir"/*.cpp "$sdir"/*.h "${STREAM_DIR}/${sname}/" 2>/dev/null || true
    done
    # Vitis host build reads ../model.h relative to the streaming dir.
    cp "${OUT_C_DIR}/model.h" "${XILINX_PROJ_DIR}/model.h" 2>/dev/null || true
    if [[ "$DEVICE" != "zcu104" ]]; then
        local GEN_DIR="${PROJ_BASE}/${PROJ_NAME}/xilinx/streaming"
        if [[ ! -f "${GEN_DIR}/${STREAM_VIVADO_TCL}" ]]; then
            echo "[Error] ${GEN_DIR}/${STREAM_VIVADO_TCL} not found; regenerate the project with this converter (--streaming)."
            exit 1
        fi
        for sdir in "${GEN_DIR}"/stage*/; do
            cp "$sdir/run_hls_stage.tcl" "${STREAM_DIR}/$(basename "$sdir")/"
        done
        cp "${GEN_DIR}/${STREAM_VIVADO_TCL}" "${GEN_DIR}/run_vitis_streaming.tcl" "${GEN_DIR}/main_sd_streaming.c" "${STREAM_DIR}/"
        mkdir -p "${STREAM_DIR}/boards"
        cp "${HLS_TEMPLATE_DIR}"/boards/* "${STREAM_DIR}/boards/"
    fi

    echo -e "\n[1/3] Per-stage HLS synthesis (can take a while for large models) ..."
    run_timed "HLS (all stages)" bash "${ROOT_DIR}/script/run_streaming_hls.sh" "${PROJ_NAME}" "${STREAM_DIR}"

    # Each stage must have exported its IP before Vivado can integrate them.
    local n_stage n_ip
    n_stage=$(find "${STREAM_DIR}" -maxdepth 1 -type d -name 'stage*' | wc -l)
    n_ip=$(find "${STREAM_DIR}"/stage*/ip_export -name 'export.zip' 2>/dev/null | wc -l)
    if [[ "$n_ip" -lt "$n_stage" ]]; then
        fail_with_log "only ${n_ip}/${n_stage} streaming stages produced IP (export.zip missing); see also ${STREAM_DIR}/stage*/hls_log.txt"
    fi

    echo -e "\n[2/3] Vivado streaming integration (can take hours for large designs) ..."
    cd "${STREAM_DIR}"
    run_timed "Vivado" vivado -mode batch -source "${STREAM_VIVADO_TCL}" -tclargs "${PROJ_NAME}"

    local BITSTREAM
    BITSTREAM=$(find "${STREAM_DIR}" -name '*_wrapper.bit' 2>/dev/null | head -1)
    if [[ -z "$BITSTREAM" ]]; then
        fail_with_log "Vivado produced no bitstream; streaming integration failed."
    fi

    echo -e "\n[3/3] Vitis (create ELF) ..."
    if [[ ! -f run_vitis_streaming.tcl || ! -f main_sd_streaming.c ]]; then
        echo "[Error] Streaming Vitis files missing; regenerate the project with --streaming."
        exit 1
    fi
    run_timed "Vitis" xsct run_vitis_streaming.tcl "${STREAM_DIR}/main_sd_streaming.c"
    local ELF_FILE="${STREAM_DIR}/vitis_streaming/SW_streaming/Debug/SW_streaming.elf"
    if [[ ! -s "$ELF_FILE" ]]; then
        fail_with_log "Vitis produced no ELF."
    fi

    echo ""
    echo "  Streaming Build Completed!"
    echo "Project: ${PROJ_NAME}"
    echo "Bitstream: ${BITSTREAM}"
    echo "ELF: ${ELF_FILE}"
}

# Monolithic Vitis HLS backend: single inference IP, then Vivado, then Vitis ELF.
run_vitis_flow() {
    require_xilinx_tools
    mkdir -p "${XILINX_SRC_DIR}"

    echo -e "\n[1/4] Copying generated code to Xilinx project ..."
    rm -f "${XILINX_SRC_DIR}"/*.c "${XILINX_SRC_DIR}"/*.cpp "${XILINX_SRC_DIR}"/*.h 2>/dev/null || true
    # Copy only .cpp and .h; .c test harnesses like main_nmnist.c break HLS.
    cp "${OUT_C_DIR}"/*.cpp "${XILINX_SRC_DIR}/" 2>/dev/null || true
    cp "${OUT_C_DIR}"/*.h "${XILINX_SRC_DIR}/" 2>/dev/null || true
    # Per-project HLS op directives (converter emits it only for --mul-impl-fabric);
    # goes next to run_hls_inference.tcl so the script can source it before csynth.
    [ -f "${OUT_C_DIR}/hls_directives.tcl" ] && cp "${OUT_C_DIR}/hls_directives.tcl" "${XILINX_PROJ_DIR}/"
    # Copy HLS/Vivado/Vitis Tcl templates
    cp "${HLS_TEMPLATE_DIR}/run_hls_inference.tcl" \
          "${XILINX_PROJ_DIR}/run_hls_inference.tcl"
    cp "${HLS_TEMPLATE_DIR}/${VIVADO_TCL}" \
          "${XILINX_PROJ_DIR}/${VIVADO_TCL}"
    if [[ "$DEVICE" != "zcu104" ]]; then
        mkdir -p "${XILINX_PROJ_DIR}/boards"
        cp "${HLS_TEMPLATE_DIR}"/boards/* "${XILINX_PROJ_DIR}/boards/"
    fi
    cp "${HLS_TEMPLATE_DIR}/run_vitis_app.tcl" \
          "${XILINX_PROJ_DIR}/run_vitis_app.tcl"

    echo -e "\n[2/4] Running Vitis HLS (can take a while for large models) ..."
    cd "${XILINX_PROJ_DIR}"
    # Skip csynth if the IP is already built (Vivado-only rerun): lets a timed-out-in-Vivado
    # arch redo just the Vivado flow with a fresh time budget, without re-running HLS.
    # Compare against cpp/, not src/: src/ is re-copied on every run.
    local HLS_IP_ZIP="${XILINX_PROJ_DIR}/hls_ip/export.zip"
    if [[ -f "$HLS_IP_ZIP" && -n "$(find "${OUT_C_DIR}" -maxdepth 1 -newer "$HLS_IP_ZIP" \
            \( -name '*.cpp' -o -name '*.h' -o -name 'hls_directives.tcl' \) -print -quit)" ]]; then
        echo "     generated code is newer than hls_ip/export.zip - rebuilding the IP"
        rm -rf "${XILINX_PROJ_DIR}/hls_ip"
    fi
    if [[ -f "$HLS_IP_ZIP" ]]; then
        echo "     hls_ip/export.zip is up to date - skipping Vitis HLS (Vivado-only rerun)"
    else
        run_timed "Vitis HLS" vitis_hls -f run_hls_inference.tcl
    fi

    # vitis_hls exits 0 even when csynth fails, so check it actually produced the IP.
    if [[ ! -f "${XILINX_PROJ_DIR}/hls_ip/export.zip" ]]; then
        fail_with_log "Vitis HLS produced no IP (hls_ip/export.zip missing); synthesis failed."
    fi

    echo -e "\n[3/4] Running Vivado (can take hours for large designs) ..."
    run_timed "Vivado" vivado -mode batch -source "${VIVADO_TCL}" -tclargs "${PROJ_NAME}"

    local BITSTREAM XSA_FILE ELF_FILE XILINX_REPORT
    BITSTREAM="${XILINX_PROJ_DIR}/vivado_${PROJ_NAME}_${BOARD_TAG}/${PROJ_NAME}_${BOARD_TAG}.runs/impl_1/design_1_wrapper.bit"
    XSA_FILE="${XILINX_PROJ_DIR}/vivado_${PROJ_NAME}_${BOARD_TAG}/${PROJ_NAME}_${BOARD_TAG}.xsa"
    if [[ ! -f "$XSA_FILE" ]]; then
        fail_with_log "Vivado produced no XSA; implementation failed."
    fi

    echo -e "\n[4/4] Vitis (create ELF) ..."
    run_timed "Vitis" xsct run_vitis_app.tcl "${ROOT_DIR}/tools/main_sd.c"
    ELF_FILE="${XILINX_PROJ_DIR}/vitis_${PROJ_NAME}/SW_${PROJ_NAME}/Debug/SW_${PROJ_NAME}.elf"
    if [[ ! -s "$ELF_FILE" ]]; then
        fail_with_log "Vitis produced no ELF."
    fi

    echo ""
    echo "  Xilinx Build Completed!"
    echo "Project: ${PROJ_NAME}"
    echo "Bitstream: ${BITSTREAM}"
    echo "XSA: ${XSA_FILE}"
    echo "ELF: ${ELF_FILE}"

    XILINX_REPORT="${XILINX_PROJ_DIR}/xilinx_report.txt"
    {
        echo "=== Xilinx Flow Report ==="
        echo "Date: $(date)"
        echo "Project: ${PROJ_NAME}"
        echo "Bitstream: ${BITSTREAM}"
        echo "XSA: ${XSA_FILE}"
        echo "ELF: ${ELF_FILE}"
    } > "${XILINX_REPORT}"
    echo "Xilinx Report: ${XILINX_REPORT}"
}

# Verify C++ code exists
if [[ ! -d "$OUT_C_DIR" ]] || ! ls "${OUT_C_DIR}"/*.cpp &>/dev/null; then
    echo "[Error] Generated C++ code not found at $OUT_C_DIR"
    echo "Run the SW flow first: ./script/run_config_sw.sh or run_custom_sw.sh"
    exit 1
fi

echo "  SNN to Bitstream - Xilinx Flow"
echo "PROJECT_NAME    = ${PROJ_NAME}"
echo "OUT_C_DIR       = ${OUT_C_DIR}"
echo "XILINX_PROJ_DIR = ${XILINX_PROJ_DIR}"
echo "DEVICE          = ${DEVICE}"

start_log "${PROJ_BASE}/${PROJ_NAME}/hw_flow.log"

if [[ -n "$(find "${PROJ_BASE}/${PROJ_NAME}" -name '*_wrapper.bit' -print -quit 2>/dev/null)" ]]; then
    echo "Note: ${PROJ_NAME} already has a bitstream; it will be rebuilt (use another --project to keep it)."
fi

# Dispatch by backend: Bambu (run_bambu.sh) > streaming (streaming/) > monolithic.
if [ -f "${OUT_C_DIR}/run_bambu.sh" ]; then
    run_bambu_flow
elif [ -d "${OUT_C_DIR}/streaming" ]; then
    run_streaming_flow
else
    run_vitis_flow
fi

# Post-implementation resource/timing/power report, persisted next to the project.
"${ROOT_DIR}/script/post_place_report.sh" "${PROJ_NAME}" \
    | tee "${PROJ_BASE}/${PROJ_NAME}/post_place_report.txt"
