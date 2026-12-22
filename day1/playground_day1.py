# Day 1 — Python Foundations for ML (from Cynaris Learning Playground)
# Run each block and observe the output

# 1. Variables & Types
name = "Cynaris AI Intern"
batch = 2026
accuracy = 0.947
print(f"Welcome, {name} | Batch: {batch} | Model Accuracy: {accuracy:.1%}")

# 2. Lists & Slicing
scores = [85, 92, 78, 95, 88, 76, 91]
print(f"All scores: {scores}")
print(f"Top 3: {sorted(scores, reverse=True)[:3]}")
print(f"Average: {sum(scores) / len(scores):.2f}")
