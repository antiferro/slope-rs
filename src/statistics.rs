pub fn print_statistics(
    performance_time: f64,
    num_prompted_tokens: usize,
    num_processed_tokens: usize,
    num_generated_tokens: usize,
) {
    macro_rules! pluralize {
        ($a:ident) => {
            if $a == 1 { "token" } else { "tokens" }
        };
    }

    println!("\x1b[90mTook {performance_time:.3} s\x1b[39m");
    println!(
        "\x1b[90m{num_prompted_tokens} {} prompted\x1b[39m",
        pluralize!(num_prompted_tokens)
    );
    println!(
        "\x1b[90m{num_processed_tokens} {} processed by the transformer \
        ({:.3} tok/s)\x1b[39m",
        pluralize!(num_prompted_tokens),
        (num_processed_tokens as f64) / performance_time
    );
    println!(
        "\x1b[90m{num_generated_tokens} {} generated\x1b[39m",
        pluralize!(num_generated_tokens)
    );
}
