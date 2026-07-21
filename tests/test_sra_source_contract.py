from pathlib import Path

required = {
    "openfgl/flcore/hytg_sp_gin_sra/__init__.py",
    "openfgl/flcore/hytg_sp_gin_sra/dataset.py",
    "openfgl/flcore/hytg_sp_gin_sra/corruption.py",
    "openfgl/flcore/hytg_sp_gin_sra/client.py",
    "openfgl/flcore/hytg_sp_gin_sra/server.py",
    "scripts/analyze_sra_headroom.py",
    "scripts/run_sra_crossdomain.sh",
    "scripts/run_sra_headroom.sh",
}

missing = [
    name for name in sorted(required)
    if not Path(name).exists()
]
assert not missing, missing

client_text = Path(
    "openfgl/flcore/hytg_sp_gin_sra/client.py"
).read_text(encoding="utf-8")
assert "rebuild_loaders_from_current_data" in client_text
assert "transform_dataset" in client_text

analyzer_text = Path(
    "scripts/analyze_sra_headroom.py"
).read_text(encoding="utf-8")
assert "personalized_vs_global" in analyzer_text
assert "PROCEED_FEDSPR_PERSONALIZED" in analyzer_text

print("PASS: SRA source contract")
