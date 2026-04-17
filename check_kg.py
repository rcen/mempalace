#!/usr/bin/env python3
import sqlite3

db_path = r'C:\Users\user\.mempalace\palace\mempalace.db'
conn = sqlite3.connect(db_path)
cursor = conn.cursor()

# Check what's in the knowledge graph
cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
tables = cursor.fetchall()
print("Tables in knowledge graph:")
for table in tables:
    print(f"  - {table[0]}")

print("\n--- Entity count by type ---")
cursor.execute("SELECT type, COUNT(*) FROM entities GROUP BY type;")
for row in cursor.fetchall():
    print(f"{row[0]}: {row[1]}")

print("\n--- Wings/Projects ---")
cursor.execute("SELECT DISTINCT subject FROM relationships WHERE predicate='has_room';")
wings = cursor.fetchall()
for wing in wings:
    print(f"Wing: {wing[0]}")
    cursor.execute("SELECT object FROM relationships WHERE subject=? AND predicate='has_room';", (wing[0],))
    rooms = cursor.fetchall()
    for room in rooms:
        print(f"  Room: {room[0]}")

conn.close()
