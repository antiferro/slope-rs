// LLM inference engine built on tenferro
// Copyright (C) 2026  Kurosawa Mutsumi
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU Affero General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU Affero General Public License for more details.
//
// You should have received a copy of the GNU Affero General Public License
// along with this program.  If not, see <https://www.gnu.org/licenses/>.

pub struct Statistics {
    pub num_prompted_tokens: usize,
    pub num_processed_tokens: usize,
    pub num_generated_tokens: usize,
}

impl Statistics {
    pub fn new() -> Self {
        Self {
            num_prompted_tokens: 0,
            num_processed_tokens: 0,
            num_generated_tokens: 0,
        }
    }

    pub fn print(&self, taken_time: f64) {
        println!(
            "\x1b[90m\
            {taken_time:.3} s • \
            {} processed by transformer ({:.3} tok/s) • \
            {} prompted • \
            {} generated\
            \x1b[39m",
            pluralize(self.num_processed_tokens),
            (self.num_processed_tokens as f64) / taken_time,
            pluralize(self.num_prompted_tokens),
            pluralize(self.num_generated_tokens),
        );
    }
}

fn pluralize(num_tokens: usize) -> String {
    if num_tokens == 1 {
        String::from("1 token")
    } else {
        format!("{num_tokens} tokens")
    }
}
