//! NNG and HTTP server for lmadapt.
//!
//! This binary provides both NNG sockets for high-performance inter-process
//! communication and an HTTP REST API for framework adapters.
//!
//! ## Endpoints
//!
//! - `GET /health` - Health check
//! - `POST /items` - Create a new item
//! - `GET /items/:item_id` - Get an item by ID
//! - `DELETE /items/:item_id` - Delete an item
//! - `GET /items/by-skill/:skill` - Get items by skill
//! - `POST /select` - Select items for a model
//! - `POST /reward` - Compute rewards (OpenRLHF-compatible)
//! - `GET /stats` - Get database statistics
//!
//! ## Usage
//!
//! ```bash
//! lmadapt-server --db-path ./data.db --http-addr 0.0.0.0:8080
//! ```

use lmadapt_server::{config, http, state};

use clap::Parser;
use tower_http::cors::{Any, CorsLayer};
use tower_http::trace::TraceLayer;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

use config::{Args, ServerConfig};
use state::AppState;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Parse command line arguments
    let args = Args::parse();

    // Initialize logging
    let log_level = match args.log_level.as_str() {
        "trace" => tracing::Level::TRACE,
        "debug" => tracing::Level::DEBUG,
        "warn" => tracing::Level::WARN,
        "error" => tracing::Level::ERROR,
        _ => tracing::Level::INFO,
    };

    tracing_subscriber::registry()
        .with(
            tracing_subscriber::fmt::layer()
                .with_target(true)
                .with_level(true),
        )
        .with(tracing_subscriber::filter::LevelFilter::from_level(
            log_level,
        ))
        .init();

    tracing::info!("Starting lmadapt-server");

    // Load configuration
    let mut config = if let Some(config_path) = &args.config {
        tracing::info!("Loading configuration from {:?}", config_path);
        ServerConfig::from_file(config_path)?
    } else {
        ServerConfig::default()
    };

    // Merge with command line arguments
    config.merge_with_args(&args);

    tracing::info!("Database path: {}", config.database.path);
    tracing::info!("HTTP address: {}", config.http.address);

    // Create application state
    let state = AppState::from_config(&config)?;

    tracing::info!(
        "Loaded {} items from database",
        state.db.stats().items_count
    );
    tracing::info!("Judge backends: {:?}", state.judge.available_backends());

    // Create router
    let mut app = http::create_router(state);

    // Add CORS if enabled
    if config.http.cors {
        tracing::info!("CORS enabled for all origins");
        app = app.layer(
            CorsLayer::new()
                .allow_origin(Any)
                .allow_methods(Any)
                .allow_headers(Any),
        );
    }

    // Add tracing
    app = app.layer(TraceLayer::new_for_http());

    // Start server
    let listener = tokio::net::TcpListener::bind(&config.http.address).await?;
    tracing::info!("Listening on {}", config.http.address);

    axum::serve(listener, app).await?;

    Ok(())
}
