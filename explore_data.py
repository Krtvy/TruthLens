import pandas as pd

# Load the dataset
print("Loading dataset...")
df = pd.read_csv('data/raw/fake reviews dataset.csv')

print("\n" + "="*60)
print("DATASET LOADED SUCCESSFULLY!")
print("="*60)

# Basic information
print(f"\nTotal reviews: {len(df)}")
print(f"Columns: {list(df.columns)}")

# First look at the data
print("\n" + "="*60)
print("FIRST 5 REVIEWS:")
print("="*60)
print(df.head())

# Check labels distribution
print("\n" + "="*60)
print("LABEL DISTRIBUTION:")
print("="*60)
print(df['label'].value_counts())

# Sample fake review
print("\n" + "="*60)
print("EXAMPLE FAKE REVIEW (CG):")
print("="*60)
fake_example = df[df['label'] == 'CG'].iloc[0]
print(fake_example['text_'])

# Sample real review
print("\n" + "="*60)
print("EXAMPLE REAL REVIEW (OR):")
print("="*60)
real_example = df[df['label'] == 'OR'].iloc[0]
print(real_example['text_'])

print("\n" + "="*60)
print("EXPLORATION COMPLETE!")
print("="*60)

# Let's see 5 more examples of each
print("\n" + "="*60)
print("5 MORE FAKE REVIEWS (CG):")
print("="*60)
fake_samples = df[df['label'] == 'CG'].sample(5)
for i, review in enumerate(fake_samples['text_'].values, 1):
    print(f"\nFake #{i}:")
    print(review)
    print("-" * 40)

print("\n" + "="*60)
print("5 MORE REAL REVIEWS (OR):")
print("="*60)
real_samples = df[df['label'] == 'OR'].sample(5)
for i, review in enumerate(real_samples['text_'].values, 1):
    print(f"\nReal #{i}:")
    print(review)
    print("-" * 40)