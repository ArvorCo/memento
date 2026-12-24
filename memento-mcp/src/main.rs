mod client;
mod models;
mod server;

use anyhow::Result;
use rmcp::{transport::stdio, ServiceExt};
use server::{McpProfile, MementoMcp};

#[tokio::main]
async fn main() -> Result<()> {
    let mut profile = McpProfile::from_env();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--version" | "-V" => {
                println!("memento-mcp {}", env!("MEMENTO_BUILD_VERSION"));
                return Ok(());
            }
            "--help" | "-h" => {
                println!(
                    "memento-mcp {}\n\nLocal stdio MCP server for mementod.\n\nOptions:\n  --profile <minimal|full>  Tool catalog profile (or env MEMENTO_MCP_PROFILE; minimal exposes 5 core tools)",
                    env!("MEMENTO_BUILD_VERSION")
                );
                return Ok(());
            }
            "--profile" => {
                let raw = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--profile requires `minimal` or `full`"))?;
                profile = McpProfile::parse(&raw)?;
            }
            other if other.starts_with("--profile=") => {
                profile = McpProfile::parse(&other["--profile=".len()..])?;
            }
            other => anyhow::bail!("unknown argument: {other}"),
        }
    }
    let service = MementoMcp::with_profile(profile).serve(stdio()).await?;
    service.waiting().await?;
    Ok(())
}
