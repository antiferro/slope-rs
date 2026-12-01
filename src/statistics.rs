pub fn print_statistics(
    taken_time: f64,
    num_prompted_tokens: usize,
    num_processed_tokens: usize,
    num_generated_tokens: usize,
) {
    println!(
        "\x1b[90m\
        {taken_time:.3} s • \
        {} processed by transformer ({:.3} tok/s) • \
        {} prompted • \
        {} generated\
        \x1b[39m",
        pluralize(num_processed_tokens),
        (num_processed_tokens as f64) / taken_time,
        pluralize(num_prompted_tokens),
        pluralize(num_generated_tokens),
    );
}

fn pluralize(num_tokens: usize) -> String {
    if num_tokens == 1 {
        String::from("1 token")
    } else {
        format!("{num_tokens} tokens")
    }
}
