#!/usr/bin/env python3
import sqlite3

db_path = r'C:\Users\user\.mempalace\palace\mempalace.db'
conn = sqlite3.connect(db_path)
cursor = conn.cursor()

cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
tables = cursor.fetchall()
print('Tables in mempalace.db:')
for t in tables:
    print(f'  {t[0]}')

# Check for content in fact table if it exists
try:
    cursor.execute("SELECT COUNT(*) FROM fact;")
    count = cursor.fetchone()[0]
    print(f"\nFact table has {count} rows")
    
    cursor.execute("SELECT DISTINCT wing FROM fact LIMIT 10;")
    wings = cursor.fetchall()
    print(f"Wings in fact table: {[w[0] for w in wings]}")
except Exception as e:
    print(f"Error querying fact table: {e}")

conn.close()
