import sys
import importlib

libraries = [
    "pandas",
    "numpy",
    "matplotlib",
    "seaborn",
    "sklearn",
    "sqlalchemy",
    "pymysql",
    "dotenv",
    "jupyter",
    "ipykernel",
    "joblib",
    "pytest",
    "cryptography"
]

print("=" * 50)
print("CUSTOMER CHURN PROJECT - ENVIRONMENT CHECK")
print("=" * 50)

print(f"Python Version: {sys.version.split()[0]}")
print(f"Python Executable: {sys.executable}\n")

failed = []

for library in libraries:
    try:
        importlib.import_module(library)
        print(f"[PASS] {library}")
    except ImportError:
        print(f"[FAIL] {library}")
        failed.append(library)

print("=" * 50)

if not failed:
    print("SUCCESS: All dependencies are installed.")
    print("Environment is ready for data analysis.")
else:
    print("Missing dependencies:", ", ".join(failed))
    sys.exit(1)

print("=" * 50)
