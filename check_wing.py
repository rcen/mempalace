#!/usr/bin/env python3
import chromadb

client = chromadb.PersistentClient(path=r'C:\Users\user\.mempalace\palace')
col = client.get_collection('mempalace_drawers')
sample = col.get(limit=10, include=['documents','metadatas'])

print("Sample documents and their wing/room metadata:\n")
for i, (doc, meta) in enumerate(zip(sample['documents'], sample['metadatas'])):
    wing = meta.get('wing', 'UNKNOWN')
    room = meta.get('room', 'UNKNOWN')
    print(f"Doc {i}: wing='{wing}', room='{room}'")
    print(f"  Preview: {doc[:80]}")
    print()
