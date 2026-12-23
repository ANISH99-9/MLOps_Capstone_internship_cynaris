# Day 2 — Functions, Lambdas & List Comprehensions (from Cynaris Learning Playground)

# TASK 1: Write a function that returns stats of a list
def describe(data):
    return {
        "count": len(data),
        "min": min(data),
        "max": max(data),
        "mean": round(sum(data) / len(data), 2),
        "range": max(data) - min(data),
    }


exam_scores = [72, 88, 65, 95, 80, 77, 91, 60]
stats = describe(exam_scores)
print("=== Summary Stats ===")
for k, v in stats.items():
    print(f"  {k}: {v}")

# TASK 2: List comprehension — filter passing scores (>= 75)
passing = [s for s in exam_scores if s >= 75]
print(f"\nPassing scores (>=75): {passing}")

# TASK 3: Lambda function — grade classification
classify = lambda s: "Distinction" if s >= 90 else ("Pass" if s >= 75 else "Needs Review")
graded = [(s, classify(s)) for s in exam_scores]
print("Graded scores:", graded)
