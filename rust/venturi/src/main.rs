//! Venturi command line entry.

mod cli;

fn main() {
    if let Err(error) = cli::run() {
        eprintln!("venturi: {error}");
        std::process::exit(1);
    }
}
