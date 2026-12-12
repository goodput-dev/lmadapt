#!/bin/bash
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  lmadapt CLI Demo
#  Demonstrates the CLI tool and HTTP server workflows
#
#  Usage:
#    bash demo.sh          # Run full demo
#    bash demo.sh --quick  # Skip server demo
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

set -e

# ─── Configuration ───────────────────────────────────────────────────────────

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLI="${SCRIPT_DIR}/target/release/lmadapt-cli"
SERVER="${SCRIPT_DIR}/target/release/lmadapt-server"
DEMO_DB="/tmp/lmadapt_demo_$$.db"
DEMO_ITEMS="/tmp/lmadapt_demo_items_$$.jsonl"
DEMO_EXPORT="/tmp/lmadapt_demo_export_$$"
SERVER_PID=""
SKIP_SERVER=false

if [[ "$1" == "--quick" ]]; then
    SKIP_SERVER=true
fi

# ─── Colors ──────────────────────────────────────────────────────────────────

RED='\033[0;31m'
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
MAGENTA='\033[0;35m'
BOLD='\033[1m'
DIM='\033[2m'
NC='\033[0m'

# ─── Helpers ─────────────────────────────────────────────────────────────────

print_header() {
    echo ""
    echo -e "${BLUE}${BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${BLUE}${BOLD}  $1${NC}"
    echo -e "${BLUE}${BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo ""
}

print_step() {
    echo -e "${GREEN}${BOLD}[Step $1]${NC} ${GREEN}$2${NC}"
    echo ""
}

print_cmd() {
    echo -e "  ${YELLOW}\$ $1${NC}"
}

print_info() {
    echo -e "  ${CYAN}→${NC} $1"
}

print_success() {
    echo -e "  ${GREEN}✓${NC} $1"
}

print_warn() {
    echo -e "  ${YELLOW}⚠${NC} $1"
}

wait_for_enter() {
    echo -e "  ${DIM}Press Enter to continue...${NC}"
    read -r
    echo ""
}

run_cmd() {
    echo -e "  ${YELLOW}\$ $1${NC}"
    echo ""
    eval "$1" 2>&1 | sed 's/^/    /'
    echo ""
}

cleanup() {
    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
    rm -f "$DEMO_DB" "$DEMO_ITEMS" 2>/dev/null || true
    rm -f "${DEMO_EXPORT}"* 2>/dev/null || true
    rm -rf "${DEMO_DB}"* 2>/dev/null || true
}

trap cleanup EXIT

# ─── Prerequisite Check ──────────────────────────────────────────────────────

print_header "lmadapt CLI & Server Demo"

echo "  This demo shows how to use lmadapt from the command line:"
echo "    1. Import training items"
echo "    2. Browse and query the item bank"
echo "    3. Run adaptive selection with different policies"
echo "    4. Export to training formats"
if [[ "$SKIP_SERVER" != true ]]; then
    echo "    5. Start HTTP server and test REST API"
fi
echo ""

# Check if binaries exist
if [[ ! -f "$CLI" ]]; then
    echo -e "${RED}CLI binary not found at: ${CLI}${NC}"
    echo ""
    echo "  Build it with:"
    echo -e "    ${YELLOW}cargo build --release -p lmadapt-cli${NC}"
    echo ""

    # Try to build
    echo -e "${CYAN}Attempting to build...${NC}"
    if cargo build --release -p lmadapt-cli -p lmadapt-server 2>&1 | tail -3; then
        echo ""
        print_success "Build complete!"
    else
        echo -e "${RED}Build failed. Please install Rust: https://rustup.rs${NC}"
        exit 1
    fi
fi

print_success "CLI binary found: ${CLI}"
if [[ "$SKIP_SERVER" != true ]] && [[ -f "$SERVER" ]]; then
    print_success "Server binary found: ${SERVER}"
fi
echo ""

wait_for_enter

# ─── Step 1: Create Sample Data ─────────────────────────────────────────────

print_step 1 "Generate Sample Training Items"

print_info "Creating ${DEMO_ITEMS} with 20 training tasks..."
echo ""

cat > "$DEMO_ITEMS" << 'ITEMS'
{"item_id":"math_001","prompt":"What is 15 + 27?","skills":["math","arithmetic"],"difficulty":0.1,"discrimination":1.2}
{"item_id":"math_002","prompt":"Calculate 8 * 7.","skills":["math","arithmetic"],"difficulty":0.15,"discrimination":1.0}
{"item_id":"math_003","prompt":"What is 144 / 12?","skills":["math","arithmetic"],"difficulty":0.2,"discrimination":1.1}
{"item_id":"math_004","prompt":"Solve for x: 3x + 7 = 22","skills":["math","algebra"],"difficulty":0.35,"discrimination":1.3}
{"item_id":"math_005","prompt":"Factor: x^2 - 9","skills":["math","algebra"],"difficulty":0.4,"discrimination":1.2}
{"item_id":"math_006","prompt":"Solve: 2x^2 - 8 = 0","skills":["math","algebra"],"difficulty":0.45,"discrimination":1.4}
{"item_id":"math_007","prompt":"Find the derivative of f(x) = 3x^2 + 2x - 1","skills":["math","calculus"],"difficulty":0.55,"discrimination":1.5}
{"item_id":"math_008","prompt":"Evaluate the integral of 2x dx from 0 to 3","skills":["math","calculus"],"difficulty":0.6,"discrimination":1.3}
{"item_id":"math_009","prompt":"Find the derivative of sin(x^2)","skills":["math","calculus"],"difficulty":0.7,"discrimination":1.6}
{"item_id":"code_001","prompt":"Write a function to reverse a string in Python.","skills":["coding","python"],"difficulty":0.2,"discrimination":1.0}
{"item_id":"code_002","prompt":"Implement a function to check if a number is prime.","skills":["coding","python"],"difficulty":0.35,"discrimination":1.2}
{"item_id":"code_003","prompt":"Write a function to find the nth Fibonacci number.","skills":["coding","python"],"difficulty":0.4,"discrimination":1.1}
{"item_id":"code_004","prompt":"Implement binary search on a sorted array.","skills":["coding","algorithms"],"difficulty":0.5,"discrimination":1.4}
{"item_id":"code_005","prompt":"Write a function to detect a cycle in a linked list.","skills":["coding","algorithms"],"difficulty":0.6,"discrimination":1.3}
{"item_id":"code_006","prompt":"Implement merge sort.","skills":["coding","algorithms"],"difficulty":0.65,"discrimination":1.5}
{"item_id":"reason_001","prompt":"If all cats are animals, and some animals are pets, can we conclude all cats are pets?","skills":["reasoning","logic"],"difficulty":0.3,"discrimination":1.0}
{"item_id":"reason_002","prompt":"A bat and ball cost $1.10 total. The bat costs $1 more than the ball. How much is the ball?","skills":["reasoning","logic"],"difficulty":0.45,"discrimination":1.6}
{"item_id":"reason_003","prompt":"Three switches control three bulbs in another room. You can only enter once. How?","skills":["reasoning","logic"],"difficulty":0.7,"discrimination":1.2}
{"item_id":"reason_004","prompt":"Prove that the square root of 2 is irrational.","skills":["reasoning","proofs"],"difficulty":0.8,"discrimination":1.4}
{"item_id":"reason_005","prompt":"Explain why there are infinitely many prime numbers.","skills":["reasoning","proofs"],"difficulty":0.75,"discrimination":1.3}
ITEMS

ITEM_COUNT=$(wc -l < "$DEMO_ITEMS")
print_success "Created ${ITEM_COUNT} items in JSONL format"
echo ""
print_info "Sample item:"
echo ""
head -1 "$DEMO_ITEMS" | python3 -m json.tool 2>/dev/null | sed 's/^/    /' || head -1 "$DEMO_ITEMS" | sed 's/^/    /'
echo ""

wait_for_enter

# ─── Step 2: Import Items ────────────────────────────────────────────────────

print_step 2 "Import Items into Database"

run_cmd "${CLI} --db-path ${DEMO_DB} import --input ${DEMO_ITEMS}"

print_success "Items imported successfully"
echo ""

wait_for_enter

# ─── Step 3: Database Statistics ─────────────────────────────────────────────

print_step 3 "View Database Statistics"

run_cmd "${CLI} --db-path ${DEMO_DB} stats"

wait_for_enter

# ─── Step 4: Browse Items ────────────────────────────────────────────────────

print_step 4 "Browse and Query Items"

print_info "List all items:"
run_cmd "${CLI} --db-path ${DEMO_DB} item list --limit 5"

print_info "Filter by skill (math):"
run_cmd "${CLI} --db-path ${DEMO_DB} item list --skill math --limit 5"

print_info "Filter by skill (coding):"
run_cmd "${CLI} --db-path ${DEMO_DB} item list --skill coding --limit 5"

print_info "Get item details:"
run_cmd "${CLI} --db-path ${DEMO_DB} item get math_007"

wait_for_enter

# ─── Step 5: Adaptive Selection ──────────────────────────────────────────────

print_step 5 "Run Adaptive Selection"

print_info "Default policy (60% frontier, 20% easy, 20% explore):"
run_cmd "${CLI} --db-path ${DEMO_DB} select --model-id demo-model --checkpoint-id initial --batch-size 10 --seed 42 --format json"

print_info "Aggressive frontier (80% frontier, 10% easy, 10% explore):"
run_cmd "${CLI} --db-path ${DEMO_DB} select --model-id demo-model --checkpoint-id initial --batch-size 10 --mixture-frontier 0.8 --mixture-easy 0.1 --mixture-explore 0.1 --seed 42 --format json"

print_info "Wide frontier band (20-80% success probability):"
run_cmd "${CLI} --db-path ${DEMO_DB} select --model-id demo-model --checkpoint-id initial --batch-size 10 --frontier-low 0.2 --frontier-high 0.8 --seed 42 --format json"

wait_for_enter

# ─── Step 6: Export Formats ──────────────────────────────────────────────────

print_step 6 "Export to Training Formats"

print_info "Export as JSONL (native format):"
run_cmd "${CLI} --db-path ${DEMO_DB} export --output ${DEMO_EXPORT}.jsonl"
echo -e "  ${DIM}First 2 lines:${NC}"
head -2 "${DEMO_EXPORT}.jsonl" | sed 's/^/    /'
echo ""

print_info "Export as Alpaca format (for instruction tuning):"
run_cmd "${CLI} --db-path ${DEMO_DB} export --output ${DEMO_EXPORT}_alpaca.json --format alpaca --limit 3"
echo -e "  ${DIM}Content:${NC}"
python3 -m json.tool "${DEMO_EXPORT}_alpaca.json" 2>/dev/null | head -20 | sed 's/^/    /' || cat "${DEMO_EXPORT}_alpaca.json" | head -20 | sed 's/^/    /'
echo ""

print_info "Export as ShareGPT format (for conversation fine-tuning):"
run_cmd "${CLI} --db-path ${DEMO_DB} export --output ${DEMO_EXPORT}_sharegpt.json --format sharegpt --limit 3"
echo -e "  ${DIM}Content:${NC}"
python3 -m json.tool "${DEMO_EXPORT}_sharegpt.json" 2>/dev/null | head -20 | sed 's/^/    /' || cat "${DEMO_EXPORT}_sharegpt.json" | head -20 | sed 's/^/    /'
echo ""

wait_for_enter

# ─── Step 7: Server Demo ────────────────────────────────────────────────────

if [[ "$SKIP_SERVER" != true ]] && [[ -f "$SERVER" ]]; then
    print_step 7 "HTTP Server & REST API"

    print_info "Starting lmadapt-server on port 18080..."
    ${SERVER} --db-path "${DEMO_DB}" --http-addr 127.0.0.1:18080 &
    SERVER_PID=$!
    sleep 1

    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        print_warn "Server failed to start, skipping server demo"
    else
        print_success "Server running (PID: ${SERVER_PID})"
        echo ""

        print_info "Health check:"
        run_cmd "curl -s http://127.0.0.1:18080/health"

        print_info "Get statistics:"
        run_cmd "curl -s http://127.0.0.1:18080/stats | python3 -m json.tool"

        print_info "Select items via REST API:"
        run_cmd "curl -s -X POST http://127.0.0.1:18080/select -H 'Content-Type: application/json' -d '{\"model_id\":\"demo-model\",\"checkpoint_id\":\"initial\",\"batch_size\":5}' | python3 -m json.tool"

        print_info "Get item by ID:"
        run_cmd "curl -s http://127.0.0.1:18080/items/math_007 | python3 -m json.tool"

        print_info "Compute rewards (OpenRLHF-compatible endpoint):"
        run_cmd "curl -s -X POST http://127.0.0.1:18080/reward -H 'Content-Type: application/json' -d '{\"queries\":[\"What is 2+2? The answer is 4.\",\"What is 3+3? The answer is 7.\"],\"prompts\":[\"What is 2+2?\",\"What is 3+3?\"]}' | python3 -m json.tool"

        print_info "Stopping server..."
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
        SERVER_PID=""
        print_success "Server stopped"
        echo ""
    fi
fi

# ─── Summary ─────────────────────────────────────────────────────────────────

print_header "Demo Complete"

echo "  What we demonstrated:"
echo ""
echo -e "    ${GREEN}✓${NC} Imported ${ITEM_COUNT} training items from JSONL"
echo -e "    ${GREEN}✓${NC} Browsed items by skill (math, coding, reasoning)"
echo -e "    ${GREEN}✓${NC} Ran adaptive selection with different policies"
echo -e "    ${GREEN}✓${NC} Exported to JSONL, Alpaca, and ShareGPT formats"
if [[ "$SKIP_SERVER" != true ]] && [[ -f "$SERVER" ]]; then
    echo -e "    ${GREEN}✓${NC} Tested HTTP server REST API endpoints"
fi
echo ""
echo "  Next steps:"
echo ""
echo -e "    ${CYAN}→${NC} Run the Python demo:  ${YELLOW}python3 scripts/demo.py${NC}"
echo -e "    ${CYAN}→${NC} Read the docs:        ${YELLOW}cd documentation && mkdocs serve${NC}"
echo -e "    ${CYAN}→${NC} Build Python module:  ${YELLOW}cd crates/lmadapt-py && maturin develop${NC}"
echo ""

cleanup
