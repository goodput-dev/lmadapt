# Item Families & Rotation

Item families group paraphrase variants of the same underlying concept. They prevent the model from memorizing specific phrasings while ensuring fair coverage of each concept.

## What Families Are

An **ItemFamily** groups multiple items that test the same skill at the same difficulty level but use different wording, context, or presentation. For example:

| Family: `addition_basic` | Prompt |
|--------------------------|--------|
| Variant 1 | "What is 2 + 3?" |
| Variant 2 | "Calculate the sum of two and three." |
| Variant 3 | "If you have 2 apples and get 3 more, how many do you have?" |

All variants share the same `family_id`, skills, and approximate difficulty, but their distinct prompts test whether the model truly understands addition versus having memorized a specific phrasing.

## Creating Families

### Setting family_id on Items

Items are assigned to families via the `family_id` field:

```python
from lmadapt import Item, ItemStore

store = ItemStore.open("./lmadapt.db")

# Create variants of the same concept
items = [
    Item(
        item_id="add_basic_v1",
        prompt="What is 2 + 3?",
        skills=["arithmetic", "addition"],
        family_id="addition_basic",  # Same family
        difficulty=0.1,
        discrimination=1.0,
    ),
    Item(
        item_id="add_basic_v2",
        prompt="Calculate the sum of two and three.",
        skills=["arithmetic", "addition"],
        family_id="addition_basic",  # Same family
        difficulty=0.1,
        discrimination=1.0,
    ),
    Item(
        item_id="add_basic_v3",
        prompt="If you have 2 apples and get 3 more, how many total?",
        skills=["arithmetic", "addition"],
        family_id="addition_basic",  # Same family
        difficulty=0.15,  # Slightly harder (word problem)
        discrimination=1.0,
    ),
]

for item in items:
    store.insert_item(item)
```

### The ItemFamily Type

In Rust, the `ItemFamily` struct defines family metadata:

```rust
pub struct ItemFamily {
    /// Unique identifier for this family
    pub family_id: String,

    /// Skills shared by all items in the family
    pub skills: Vec<String>,

    /// Additional constraints (e.g., topic, difficulty range)
    pub constraints: Vec<(String, String)>,

    /// How to rotate items in the family
    pub rotation_policy: RotationPolicy,
}
```

### Assigning Families During Import

When importing from HuggingFace, you can set family IDs based on dataset structure:

```python
from lmadapt.importers import HuggingFaceImporter, FieldMapping

# Custom mapping that uses a field as family_id
mapping = FieldMapping(
    prompt_field="question",
    id_field="id",
    skills_field="subject",
    # Items with the same "concept_id" become a family
    family_field="concept_id",
)

importer = HuggingFaceImporter(store)
result = importer.import_dataset(
    "my_dataset",
    field_mapping=mapping,
    default_skills=["math"],
)
```

## Rotation Policies

When a family has multiple variants, the rotation policy determines which variant is selected next.

### RoundRobin

Cycles through variants in a fixed sequential order. Provides maximum predictability and ensures every variant gets equal exposure.

```rust
pub enum RotationPolicy {
    /// Cycle through items in order: v1 -> v2 -> v3 -> v1 -> ...
    RoundRobin,
    // ...
}
```

| Selection | Variant Used |
|-----------|-------------|
| 1st | v1 |
| 2nd | v2 |
| 3rd | v3 |
| 4th | v1 |
| 5th | v2 |

**Best for:** Deterministic experiments, reproducibility testing, curriculum sequences.

### Random

Selects a variant uniformly at random. Over time, all variants get approximately equal exposure, but without sequential predictability.

```rust
pub enum RotationPolicy {
    // ...
    /// Random selection with uniform probability
    Random,
    // ...
}
```

**Best for:** General training, preventing ordering effects, large families.

### LeastRecentlyUsed

Always selects the variant that has been used least recently. Maximizes diversity within a session while adapting to usage patterns.

```rust
pub enum RotationPolicy {
    // ...
    /// Select the variant with the oldest last-use timestamp
    LeastRecentlyUsed,
}
```

**Best for:** Avoiding repetition, long training runs, small families where diversity matters most.

## Configuring Family Limits

The `max_family_items` parameter on `PolicyConfig` limits how many items from the same family can appear in a single batch. This prevents over-representation of any single concept.

### In Python

```python
from lmadapt import SelectionPolicy

# Allow at most 2 items from the same family per batch
policy = SelectionPolicy(
    max_family_items=2,
    frontier_band=(0.3, 0.7),
    mixture_frontier=0.6,
    mixture_easy=0.2,
    mixture_explore=0.2,
)
```

### In Server Configuration

```json
{
  "selection": {
    "max_family_items": 3,
    "frontier_low": 0.3,
    "frontier_high": 0.7
  }
}
```

### In Rust

```rust
use lmadapt_types::PolicyConfig;

let config = PolicyConfig::default_policy();
// config.max_family_items is 3 by default

// Custom policy with stricter family limits
let strict_config = PolicyConfig {
    max_family_items: 1,  // Only 1 item per family per batch
    ..PolicyConfig::default_policy()
};
```

!!! tip "Choosing max_family_items"
    - **1:** Maximum diversity, never repeat a concept in one batch
    - **2-3:** Good balance for most training scenarios (default is 3)
    - **5+:** Only useful with very large families and large batch sizes

## Use Cases

### Avoid Memorization

Without families, a model might memorize "What is 2 + 3? -> 5" without learning addition. Rotating through paraphrase variants forces genuine understanding.

```python
# These all test the same skill but prevent memorization
family_items = [
    ("What is 7 * 8?", "multiplication_56"),
    ("Calculate 7 times 8.", "multiplication_56"),
    ("Find the product of seven and eight.", "multiplication_56"),
    ("A grid has 7 rows and 8 columns. How many cells?", "multiplication_56"),
]
```

### Test Generalization

Use families to verify a model generalizes across formats:

```python
# Same concept, different formats
code_family = [
    Item(item_id="sort_v1", prompt="Write a function to sort a list.",
         family_id="sorting", skills=["coding"]),
    Item(item_id="sort_v2", prompt="Implement bubble sort in Python.",
         family_id="sorting", skills=["coding"]),
    Item(item_id="sort_v3", prompt="Given [3,1,4,1,5], return the sorted list.",
         family_id="sorting", skills=["coding"]),
]
```

### Maintain Freshness

For long training runs, families prevent the model from seeing the exact same prompt repeatedly, which can cause overfitting to specific tokens:

```python
# Over a 10,000-step run, the model sees different framings
# instead of the same prompt hundreds of times
store.update_item("item_001", family_id="concept_A")
store.update_item("item_002", family_id="concept_A")
store.update_item("item_003", family_id="concept_A")
```

## Managing Families

### Querying by Family

```bash
# CLI: list items in a family
lmadapt-cli item list --family addition_basic

# REST: get items by family
curl http://localhost:8080/items/by-family/addition_basic
```

### Updating Family Assignments

```bash
# CLI: assign an item to a family
lmadapt-cli item update item_042 --family-id "algebra_quadratic"

# CLI: remove from family (set to empty)
lmadapt-cli item update item_042 --family-id ""
```

```python
# Python: update family assignment
from lmadapt import ItemUpdate

update = ItemUpdate(family_id="new_family_id")
store.update_item("item_042", update)
```

### Listing Families

```bash
# Show all families and their sizes
lmadapt-cli item list --group-by-family

# Output:
# Family: addition_basic (3 items)
#   - add_basic_v1: "What is 2 + 3?"
#   - add_basic_v2: "Calculate the sum of two and three."
#   - add_basic_v3: "If you have 2 apples and get 3 more..."
#
# Family: multiplication_56 (4 items)
#   - mult_56_v1: "What is 7 * 8?"
#   ...
```

## Best Practices

### Family Size

| Family Size | Recommendation |
|-------------|---------------|
| 1 item | Not a family -- no rotation benefit |
| 2-3 items | Minimum for rotation to be meaningful |
| 4-6 items | Ideal for most use cases |
| 7-10 items | Good for high-exposure concepts |
| 10+ items | Consider splitting into sub-families |

### When to Use Families

- **Use families when:** items are paraphrases, reformulations, or structural variants of the same concept
- **Do not use families when:** items test genuinely different skills or difficulty levels, even if superficially similar

### Diversity Within Families

Ensure variants are meaningfully different:

!!! success "Good Family Diversity"
    - Different sentence structures
    - Different contexts (abstract vs. applied)
    - Different response formats expected
    - Different levels of context provided

!!! failure "Poor Family Diversity"
    - Only minor word substitutions ("compute" vs. "calculate")
    - Same structure with different numbers only
    - Variants that are effectively identical to an LLM

### Difficulty Consistency

Items within a family should have similar difficulty:

```python
# Good: all variants are approximately equal difficulty
Item(item_id="v1", difficulty=0.3, family_id="algebra_linear")
Item(item_id="v2", difficulty=0.32, family_id="algebra_linear")
Item(item_id="v3", difficulty=0.28, family_id="algebra_linear")

# Bad: mixing easy and hard variants in one family
Item(item_id="v1", difficulty=0.1, family_id="mixed_bad")  # trivial
Item(item_id="v2", difficulty=0.9, family_id="mixed_bad")  # very hard
```

!!! warning "Difficulty Variance"
    If items in a family have very different difficulties, the adaptive selection may behave unpredictably -- selecting an item based on one difficulty but delivering a variant with a different difficulty.
