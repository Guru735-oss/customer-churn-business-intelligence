from sqlalchemy import text
from config import engine

print("=" * 50)
print("MYSQL DATABASE CONNECTION TEST")
print("=" * 50)

try:

    with engine.connect() as connection:

        version = connection.execute(
            text("SELECT VERSION()")
        ).scalar()

        database = connection.execute(
            text("SELECT DATABASE()")
        ).scalar()

        print("[PASS] MySQL connection successful.")
        print(f"MySQL Version: {version}")
        print(f"Connected Database: {database}")

except Exception as error:

    print("[FAIL] Database connection failed.")
    print(error)
    raise SystemExit(1)

finally:
    engine.dispose()

print("=" * 50)