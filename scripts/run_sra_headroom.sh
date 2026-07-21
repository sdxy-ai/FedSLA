#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"
SCENARIOS="${SCENARIOS:-sm7 cross10}"
SEEDS="${SEEDS:-0 1}"
ROUNDS="${ROUNDS:-30}"
PATTERNS="${PATTERNS:-uniform mixed}"
RATES="${RATES:-0.30}"
RESTORE_FRACTIONS="${RESTORE_FRACTIONS:-0 0.25 0.50 0.75 1.0}"
FORCE="${FORCE:-0}"
PREFIX="${PREFIX:-sra_audit}"

scenario_config() {
    case "$1" in
        sm7)
            echo "MUTAG,BZR,COX2,DHFR,PTC_MR,AIDS,NCI1|7"
            ;;
        cross10)
            echo "MUTAG,BZR,COX2,DHFR,PTC_MR,AIDS,NCI1,PROTEINS,DD,ENZYMES|10"
            ;;
        *)
            echo "[FATAL] unknown scenario: $1" >&2
            exit 1
            ;;
    esac
}

for SCENARIO_TAG in ${SCENARIOS}; do
    CONFIG="$(scenario_config "${SCENARIO_TAG}")"
    DATASETS_CSV="${CONFIG%|*}"
    CLIENTS="${CONFIG#*|}"

    for SEED in ${SEEDS}; do
        # Clean topology is shared by all pattern/rate comparisons.
        GPU="${GPU}" \
        SCENARIO_TAG="${SCENARIO_TAG}" \
        DATASETS_CSV="${DATASETS_CSV}" \
        CLIENTS="${CLIENTS}" \
        SEED="${SEED}" \
        ROUNDS="${ROUNDS}" \
        PATTERN=clean \
        CORRUPTION_RATE=0 \
        RESTORE_FRACTION=0 \
        FORCE="${FORCE}" \
        PREFIX="${PREFIX}" \
        bash scripts/run_sra_crossdomain.sh

        for PATTERN in ${PATTERNS}; do
            for RATE in ${RATES}; do
                for RESTORE in ${RESTORE_FRACTIONS}; do
                    GPU="${GPU}" \
                    SCENARIO_TAG="${SCENARIO_TAG}" \
                    DATASETS_CSV="${DATASETS_CSV}" \
                    CLIENTS="${CLIENTS}" \
                    SEED="${SEED}" \
                    ROUNDS="${ROUNDS}" \
                    PATTERN="${PATTERN}" \
                    CORRUPTION_RATE="${RATE}" \
                    RESTORE_FRACTION="${RESTORE}" \
                    FORCE="${FORCE}" \
                    PREFIX="${PREFIX}" \
                    bash scripts/run_sra_crossdomain.sh
                done
            done
        done
    done
done

echo "[DONE] SRA headroom runs"
