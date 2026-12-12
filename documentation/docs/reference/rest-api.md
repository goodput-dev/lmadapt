# REST API Reference

Base URL: `http://localhost:8080` (default)

All request/response bodies are JSON. Content-Type: `application/json`.

---

## Health Check

```
GET /health
```

**Response:** `200 OK`

```json
"ok"
```

---

## Database Stats

```
GET /stats
```

**Response:** `200 OK`

```json
{
  "items_count": 1500,
  "attempts_count": 45000,
  "competence_count": 12,
  "size_on_disk_bytes": 2048576
}
```

---

## Items

### Create Item

```
POST /items
```

**Request Body:**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `item_id` | string | yes | Unique identifier |
| `prompt` | string | yes | Task prompt |
| `skills` | string[] | yes | Skill tags |
| `difficulty` | float | no | IRT difficulty (default: 0.0) |
| `discrimination` | float | no | IRT discrimination (default: 1.0) |
| `family_id` | string | no | Family group ID |
| `format` | string | no | `FreeForm`, `ShortAnswer`, `MultipleChoice`, `Code` |
| `eval_type` | string | no | `LlmRubric`, `ExactMatch`, `UnitTest`, `Ensemble` |
| `exposure_cap` | int | no | Max selection count |
| `active` | bool | no | Selectable (default: true) |
| `source` | string | no | Origin dataset |
| `created_by` | string | no | Creator |
| `license` | string | no | License ID |
| `metadata` | object | no | Arbitrary key-value pairs |

**Response:** `201 Created`

```json
{
  "item_id": "calc-001",
  "prompt": "Solve: 2x + 3 = 7",
  "skills": ["algebra", "linear-equations"],
  "difficulty": 0.5,
  "discrimination": 1.2,
  "family_id": null,
  "format": null,
  "eval_type": null,
  "exposure_cap": null,
  "active": true,
  "source": null,
  "created_by": null,
  "updated_by": null,
  "created_at": "2025-01-15T10:30:00Z",
  "updated_at": "2025-01-15T10:30:00Z",
  "license": null,
  "metadata": null
}
```

**Errors:**

| Status | Description |
|--------|-------------|
| `400` | Invalid request body or missing required fields |
| `409` | Item with this ID already exists |

**Examples:**

```bash
curl -X POST http://localhost:8080/items \
  -H "Content-Type: application/json" \
  -d '{
    "item_id": "calc-001",
    "prompt": "Solve: 2x + 3 = 7",
    "skills": ["algebra"],
    "difficulty": 0.5
  }'
```

```python
import requests

resp = requests.post("http://localhost:8080/items", json={
    "item_id": "calc-001",
    "prompt": "Solve: 2x + 3 = 7",
    "skills": ["algebra"],
    "difficulty": 0.5,
})
item = resp.json()
```

---

### Get Item

```
GET /items/:id
```

**Response:** `200 OK` -- Item JSON (same format as create response)

**Errors:**

| Status | Description |
|--------|-------------|
| `404` | Item not found |

**Examples:**

```bash
curl http://localhost:8080/items/calc-001
```

```python
resp = requests.get("http://localhost:8080/items/calc-001")
if resp.status_code == 200:
    item = resp.json()
```

---

### Update Item

```
PATCH /items/:id
```

**Request Body:** Partial update -- only included fields are modified.

| Field | Type | Description |
|-------|------|-------------|
| `prompt` | string | Updated prompt text |
| `skills` | string[] | Replace skill tags |
| `family_id` | string | Family group |
| `difficulty` | float | IRT difficulty |
| `discrimination` | float | IRT discrimination |
| `active` | bool | Selectable flag |
| `source` | string | Origin |
| `license` | string | License |
| `metadata` | object | Metadata (replaces entirely) |
| `exposure_cap` | int | Max selections |
| `format` | string | Item format |
| `eval_type` | string | Evaluation type |
| `updated_by` | string | Updater identifier |

**Response:** `200 OK` -- Updated item JSON

**Errors:**

| Status | Description |
|--------|-------------|
| `400` | Invalid field values |
| `404` | Item not found |

**Examples:**

```bash
curl -X PATCH http://localhost:8080/items/calc-001 \
  -H "Content-Type: application/json" \
  -d '{"difficulty": 0.8, "active": false}'
```

```python
resp = requests.patch("http://localhost:8080/items/calc-001", json={
    "difficulty": 0.8,
    "active": False,
    "updated_by": "calibrator",
})
```

---

### Delete Item

```
DELETE /items/:id
```

**Response:** `204 No Content`

**Errors:**

| Status | Description |
|--------|-------------|
| `404` | Item not found |

**Examples:**

```bash
curl -X DELETE http://localhost:8080/items/calc-001
```

```python
resp = requests.delete("http://localhost:8080/items/calc-001")
assert resp.status_code == 204
```

---

### Items by Skill

```
GET /items/by-skill/:skill
```

**Response:** `200 OK`

```json
["calc-001", "calc-002", "calc-015"]
```

Returns a list of item IDs matching the given skill.

**Examples:**

```bash
curl http://localhost:8080/items/by-skill/algebra
```

```python
resp = requests.get("http://localhost:8080/items/by-skill/algebra")
item_ids = resp.json()  # ["calc-001", "calc-002", ...]
```

---

## Selection

### Select Items

```
POST /select
```

Selects a batch of items using adaptive IRT-based selection.

**Request Body:**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `model_id` | string | yes | Model identifier |
| `checkpoint_id` | string | yes | Checkpoint identifier |
| `batch_size` | int | yes | Number of items to select |
| `policy` | object | no | Policy configuration override |

**Policy object:**

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `policy_id` | string | `"default"` | Policy identifier |
| `frontier_band` | [float, float] | `[0.3, 0.7]` | Probability range for frontier items |
| `mixture` | object | `{frontier: 0.7, easy: 0.2, explore: 0.1}` | Category proportions |
| `exposure_limit` | int | none | Max selections per item |

**Response:** `200 OK`

```json
{
  "item_ids": ["calc-001", "calc-003", "calc-007"],
  "prompts": ["Solve: 2x + 3 = 7", "..."],
  "skills": [["algebra"], ["calculus"], ["algebra", "geometry"]],
  "frontier_count": 11,
  "easy_count": 3,
  "explore_count": 2,
  "skill_distribution": {"algebra": 8, "calculus": 5, "geometry": 3}
}
```

**Errors:**

| Status | Description |
|--------|-------------|
| `400` | Invalid request body |
| `422` | No items available for selection |

**Examples:**

```bash
curl -X POST http://localhost:8080/select \
  -H "Content-Type: application/json" \
  -d '{
    "model_id": "llama-7b",
    "checkpoint_id": "step-5000",
    "batch_size": 16,
    "policy": {
      "frontier_band": [0.25, 0.75],
      "mixture": {"frontier": 0.6, "easy": 0.3, "explore": 0.1}
    }
  }'
```

```python
resp = requests.post("http://localhost:8080/select", json={
    "model_id": "llama-7b",
    "checkpoint_id": "step-5000",
    "batch_size": 16,
})
result = resp.json()
for item_id, prompt in zip(result["item_ids"], result["prompts"]):
    print(f"{item_id}: {prompt[:50]}")
```

---

## Reward

### Score Completions

```
POST /reward
```

Also available at `POST /get_reward` (alias).

Scores model completions using a configured judge backend.

**Request Body:**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `queries` | string[] | yes | Model completions to score |
| `prompts` | string[] | yes | Corresponding prompts |
| `labels` | string[] | no | Reference answers |
| `backend` | string | no | Judge backend name |

**Response:** `200 OK`

```json
{
  "rewards": [0.85, 0.12, 0.95],
  "kl_rewards": [0.82, 0.10, 0.92],
  "filter_score": 0.67
}
```

**Errors:**

| Status | Description |
|--------|-------------|
| `400` | Mismatched array lengths or missing fields |
| `503` | Judge backend unavailable |

**Examples:**

```bash
curl -X POST http://localhost:8080/reward \
  -H "Content-Type: application/json" \
  -d '{
    "queries": ["x = 2", "x = 5"],
    "prompts": ["Solve: 2x + 3 = 7", "Solve: 2x + 3 = 7"]
  }'
```

```python
resp = requests.post("http://localhost:8080/reward", json={
    "queries": ["x = 2", "x = 5"],
    "prompts": ["Solve: 2x + 3 = 7", "Solve: 2x + 3 = 7"],
    "labels": ["x = 2", "x = 2"],
    "backend": "gpt4",
})
rewards = resp.json()["rewards"]
```

---

## Calibration

### Calibrate Items

```
POST /calibrate
```

Runs automated calibration to estimate item difficulty from historical attempts or LLM-based assessment.

**Request Body:**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `item_ids` | string[] | no | Specific items to calibrate (all if omitted) |
| `skill` | string | no | Filter items by skill |
| `limit` | int | no | Max items to process |
| `uncalibrated_only` | bool | no | Only items lacking calibration data |
| `backend` | string | no | Judge backend for LLM-based calibration |
| `taxonomy` | string[] | no | Skill taxonomy for classification |
| `classify_skills` | bool | no | Whether to assign skills during calibration |

**Response:** `200 OK`

```json
{
  "calibrated": 45,
  "failed": 2,
  "avg_difficulty": 0.42,
  "results": [
    {
      "item_id": "calc-001",
      "difficulty": 0.5,
      "pass_rate": 0.65,
      "n_attempts": 20,
      "skills": ["algebra"]
    }
  ]
}
```

**Errors:**

| Status | Description |
|--------|-------------|
| `400` | Invalid parameters |
| `503` | Judge backend unavailable |

**Examples:**

```bash
curl -X POST http://localhost:8080/calibrate \
  -H "Content-Type: application/json" \
  -d '{
    "skill": "algebra",
    "uncalibrated_only": true,
    "backend": "gpt4"
  }'
```

```python
resp = requests.post("http://localhost:8080/calibrate", json={
    "item_ids": ["calc-001", "calc-002", "calc-003"],
    "backend": "gpt4",
    "classify_skills": True,
    "taxonomy": ["algebra", "calculus", "geometry"],
})
print(f"Calibrated: {resp.json()['calibrated']}")
```

---

### Calibration Status

```
GET /calibrate/status?skill=SKILL
```

**Query Parameters:**

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `skill` | string | no | Filter by skill |

**Response:** `200 OK`

```json
{
  "total_items": 150,
  "calibrated": 120,
  "uncalibrated": 30,
  "percent_calibrated": 80.0,
  "avg_difficulty": 0.45,
  "difficulty_distribution": {
    "easy": 35,
    "medium": 55,
    "hard": 30
  }
}
```

**Examples:**

```bash
curl "http://localhost:8080/calibrate/status?skill=algebra"
```

```python
resp = requests.get("http://localhost:8080/calibrate/status", params={"skill": "algebra"})
status = resp.json()
print(f"{status['percent_calibrated']}% calibrated")
```

---

## Common Error Response Format

All error responses follow this structure:

```json
{
  "error": "Description of what went wrong"
}
```

| Status Code | Meaning |
|-------------|---------|
| `400` | Bad Request -- invalid input |
| `404` | Not Found -- resource does not exist |
| `409` | Conflict -- resource already exists |
| `422` | Unprocessable Entity -- valid syntax but cannot fulfill |
| `500` | Internal Server Error |
| `503` | Service Unavailable -- backend dependency down |
