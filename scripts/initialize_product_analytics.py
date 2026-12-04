from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from streamsense.analytics.product_events import ProductEventStore

if __name__ == "__main__":
    store = ProductEventStore()
    print("Product analytics database initialized.")
    print("Database:", store.db_path)
    print("Existing events:", store.count_events())
