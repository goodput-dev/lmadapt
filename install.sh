#!/usr/bin/env bash
set -euo pipefail

# lmadapt installation script
# Installs Rust toolchain (if needed), builds CLI/server, and installs Python bindings

VERSION="0.1.0"

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
BOLD='\033[1m'
NC='\033[0m' # No Color

# Flags
SKIP_RUST_INSTALL=false
PYTHON_ONLY=false
VERBOSE=false

usage() {
    cat << EOF
${BOLD}lmadapt installer${NC} v${VERSION}

${BOLD}USAGE:${NC}
    ./install.sh [OPTIONS]

${BOLD}OPTIONS:${NC}
    -h, --help              Show this help message
    --skip-rust-install     Don't prompt to install Rust (fail if missing)
    --python-only           Only install Python bindings (skip CLI/server build)
    -v, --verbose           Show detailed output

${BOLD}EXAMPLES:${NC}
    ./install.sh                    # Full installation
    ./install.sh --python-only      # Python bindings only
    ./install.sh --skip-rust-install # Assume Rust is installed

${BOLD}REQUIREMENTS:${NC}
    - Linux or macOS (Windows users: use WSL)
    - Python 3.8+ with pip
    - Rust 1.75+ (will offer to install via rustup)
EOF
}

log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[OK]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

log_step() {
    echo -e "\n${BOLD}==>${NC} $1"
}

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -h|--help)
            usage
            exit 0
            ;;
        --skip-rust-install)
            SKIP_RUST_INSTALL=true
            shift
            ;;
        --python-only)
            PYTHON_ONLY=true
            shift
            ;;
        -v|--verbose)
            VERBOSE=true
            shift
            ;;
        *)
            log_error "Unknown option: $1"
            usage
            exit 1
            ;;
    esac
done

# Detect OS
detect_os() {
    log_step "Detecting operating system"

    case "$(uname -s)" in
        Linux*)
            OS="linux"
            log_success "Linux detected"
            ;;
        Darwin*)
            OS="macos"
            log_success "macOS detected"
            ;;
        MINGW*|MSYS*|CYGWIN*)
            log_error "Windows detected. Please use WSL (Windows Subsystem for Linux)."
            echo "  Install WSL: https://docs.microsoft.com/en-us/windows/wsl/install"
            exit 1
            ;;
        *)
            log_error "Unsupported operating system: $(uname -s)"
            exit 1
            ;;
    esac
}

# Check Python
check_python() {
    log_step "Checking Python installation"

    if command -v python3 &> /dev/null; then
        PYTHON_CMD="python3"
    elif command -v python &> /dev/null; then
        PYTHON_CMD="python"
    else
        log_error "Python not found. Please install Python 3.8 or later."
        exit 1
    fi

    PYTHON_VERSION=$($PYTHON_CMD -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
    PYTHON_MAJOR=$($PYTHON_CMD -c "import sys; print(sys.version_info.major)")
    PYTHON_MINOR=$($PYTHON_CMD -c "import sys; print(sys.version_info.minor)")

    if [[ $PYTHON_MAJOR -lt 3 ]] || [[ $PYTHON_MAJOR -eq 3 && $PYTHON_MINOR -lt 8 ]]; then
        log_error "Python 3.8+ required, found $PYTHON_VERSION"
        exit 1
    fi

    log_success "Python $PYTHON_VERSION found"

    # Check pip
    if ! $PYTHON_CMD -m pip --version &> /dev/null; then
        log_error "pip not found. Please install pip."
        exit 1
    fi
    log_success "pip available"
}

# Check/install Rust
check_rust() {
    if $PYTHON_ONLY; then
        log_info "Skipping Rust check (--python-only)"
        return
    fi

    log_step "Checking Rust installation"

    if command -v rustc &> /dev/null && command -v cargo &> /dev/null; then
        RUST_VERSION=$(rustc --version | cut -d' ' -f2)
        log_success "Rust $RUST_VERSION found"

        # Check version >= 1.75
        RUST_MAJOR=$(echo $RUST_VERSION | cut -d'.' -f1)
        RUST_MINOR=$(echo $RUST_VERSION | cut -d'.' -f2)

        if [[ $RUST_MAJOR -lt 1 ]] || [[ $RUST_MAJOR -eq 1 && $RUST_MINOR -lt 75 ]]; then
            log_warn "Rust 1.75+ recommended, found $RUST_VERSION"
            log_info "Run: rustup update stable"
        fi
    else
        if $SKIP_RUST_INSTALL; then
            log_error "Rust not found and --skip-rust-install specified"
            exit 1
        fi

        log_warn "Rust not found"
        echo ""
        read -p "Install Rust via rustup? [Y/n] " -n 1 -r
        echo ""

        if [[ $REPLY =~ ^[Nn]$ ]]; then
            log_error "Rust is required to build lmadapt"
            echo "  Install manually: https://rustup.rs"
            exit 1
        fi

        log_info "Installing Rust via rustup..."
        curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
        source "$HOME/.cargo/env"
        log_success "Rust installed"
    fi
}

# Build Rust components
build_rust() {
    if $PYTHON_ONLY; then
        log_info "Skipping Rust build (--python-only)"
        return
    fi

    log_step "Building lmadapt CLI and server"

    if $VERBOSE; then
        cargo build --release -p lmadapt-cli -p lmadapt-server
    else
        cargo build --release -p lmadapt-cli -p lmadapt-server 2>&1 | tail -5
    fi

    log_success "CLI and server built"

    # Add to PATH suggestion
    INSTALL_DIR="$(pwd)/target/release"
    if [[ ":$PATH:" != *":$INSTALL_DIR:"* ]]; then
        log_info "Add to PATH: export PATH=\"\$PATH:$INSTALL_DIR\""
    fi
}

# Install Python bindings
install_python() {
    log_step "Installing Python bindings"

    # Check for maturin
    if ! $PYTHON_CMD -m pip show maturin &> /dev/null; then
        log_info "Installing maturin..."
        $PYTHON_CMD -m pip install maturin --quiet
    fi

    cd crates/lmadapt-py

    log_info "Building Python extension..."
    if $VERBOSE; then
        $PYTHON_CMD -m maturin develop --release
    else
        $PYTHON_CMD -m maturin develop --release 2>&1 | tail -3
    fi

    cd ../..

    log_success "Python bindings installed"
}

# Verify installation
verify() {
    log_step "Verifying installation"

    ERRORS=0

    # Check CLI
    if ! $PYTHON_ONLY; then
        if ./target/release/lmadapt --version &> /dev/null; then
            CLI_VERSION=$(./target/release/lmadapt --version 2>&1 | head -1)
            log_success "CLI: $CLI_VERSION"
        else
            log_error "CLI verification failed"
            ERRORS=$((ERRORS + 1))
        fi
    fi

    # Check Python
    if $PYTHON_CMD -c "import lmadapt; print(f'lmadapt {lmadapt.__version__}')" 2>/dev/null; then
        PY_VERSION=$($PYTHON_CMD -c "import lmadapt; print(lmadapt.__version__)")
        log_success "Python: lmadapt $PY_VERSION"
    else
        log_error "Python bindings verification failed"
        ERRORS=$((ERRORS + 1))
    fi

    if [[ $ERRORS -gt 0 ]]; then
        log_error "Verification failed with $ERRORS error(s)"
        exit 1
    fi
}

# Print success message
success_message() {
    echo ""
    echo -e "${GREEN}${BOLD}Installation complete!${NC}"
    echo ""
    echo -e "${BOLD}Quick start:${NC}"
    echo ""
    echo "  # Python"
    echo "  from lmadapt import ItemStore, SelectionPolicy"
    echo "  store = ItemStore.open('items.db')"
    echo ""
    if ! $PYTHON_ONLY; then
        echo "  # CLI"
        echo "  ./target/release/lmadapt --help"
        echo ""
    fi
    echo -e "${BOLD}Documentation:${NC}"
    echo "  https://github.com/your-org/lmadapt/tree/main/documentation"
    echo ""
}

# Main
main() {
    echo -e "${BOLD}lmadapt installer${NC} v${VERSION}"
    echo ""

    detect_os
    check_python
    check_rust
    build_rust
    install_python
    verify
    success_message
}

main
