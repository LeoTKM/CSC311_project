"""Build the report's development-code archive without the dataset or model binaries."""
import hashlib
from pathlib import Path
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ('analysis/', 'data_preprocessing/', 'data_visualization/', 'train/', 'MLP_training/')
EVIDENCE = (
    'MLP_training/out/optuna/trials.csv',
    'MLP_training/out/optuna/best_params.json',
    'MLP_training/out/final_train/metrics.json',
    'MLP_training/out/final_train/validation_confusion.csv',
    'MLP_training/out/final_trainval/metrics.json',
    'MLP_training/out/test_eval/test_metrics.json',
    'MLP_training/out/test_eval/test_confusion.csv',
    'analysis/out/models/comparison.csv',
    'analysis/out/models/selected_configs.json',
    'train/softmax/results/metrics.json',
    'train/softmax/results/selected_config.json',
    'train/softmax/results/search_summary.csv',
    'train/softmax/results/nested_cv.json',
    'train/softmax/results/local_test/test_metrics.json',
    'random_forest_deliverables/forest_search_v1/selection_rationale.json',
    'random_forest_deliverables/forest_validation_v1/validation_metrics.json',
    'random_forest_deliverables/forest_final_v1/test_metrics.json',
    'random_forest_deliverables/v2_forest/validation_metrics.json',
    'random_forest_deliverables/v3_forest/validation_metrics.json',
    'random_forest_deliverables/report_forest/reproduction.json',
)

def main():
    tracked = subprocess.check_output(['git', '-C', str(ROOT), 'ls-files'], text=True).splitlines()
    files = {}
    for name in tracked:
        p = Path(name)
        if name.startswith(FOLDERS) and (p.suffix in {'.py', '.ipynb', '.yaml'} or p.name == 'requirements.txt'):
            files['code/' + name] = ROOT / name
    for name in EVIDENCE:
        files['code/' + name] = ROOT / name
    for name in ('ensemble/compare_oof.py', 'ensemble/README.md',
                 'MLP_training/README.md', 'MLP_training/TUNING_EVIDENCE.md',
                 'report/build_code_zip.py'):
        files['code/' + name] = ROOT / name
    files['code/prediction/pred.py'] = ROOT / 'report/pred.py'
    files['code/README_CODE.md'] = ROOT / 'report/README_SUBMISSION.md'
    output = ROOT / 'report/code.zip'
    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, path in sorted(files.items()):
            assert '/data/' not in name and '..' not in Path(name).parts
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, path.read_bytes())
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == set(files)
        assert all(archive.read(name) == path.read_bytes() for name, path in files.items())
    print(f'{len(files)} current files; no data/ directory; all archived bytes verified')
    print(f'code.zip SHA256: {hashlib.sha256(output.read_bytes()).hexdigest()}')
    print(f'Unchanged predictor SHA256: {hashlib.sha256((ROOT / "report/pred.py").read_bytes()).hexdigest()}')

if __name__ == '__main__':
    main()
