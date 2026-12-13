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

pub struct IncrementalUtf8Decoder {
    unfinished_utf8_bytes: Vec<u8>,
}

impl IncrementalUtf8Decoder {
    pub fn new() -> Self {
        Self {
            unfinished_utf8_bytes: Vec::new(),
        }
    }

    pub fn decode(&mut self, new_utf8_bytes: Vec<u8>) -> String {
        let mut utf8_bytes = self.unfinished_utf8_bytes.clone();
        utf8_bytes.extend(new_utf8_bytes);

        let mut decoded = String::new();
        loop {
            match str::from_utf8(&utf8_bytes) {
                Ok(valid_str) => {
                    decoded.push_str(valid_str);

                    self.unfinished_utf8_bytes.clear();
                    return decoded;
                }
                Err(err) => {
                    let (valid_utf8_bytes, invalid_utf8_bytes) =
                        utf8_bytes.split_at(err.valid_up_to());

                    let valid_str = str::from_utf8(valid_utf8_bytes).unwrap();
                    decoded.push_str(valid_str);

                    match err.error_len() {
                        None => {
                            self.unfinished_utf8_bytes = invalid_utf8_bytes.to_vec();
                            return decoded;
                        }
                        Some(error_len) => {
                            decoded.push(char::REPLACEMENT_CHARACTER);

                            utf8_bytes = invalid_utf8_bytes[error_len..].to_vec();
                        }
                    }
                }
            }
        }
    }

    pub fn flush(&mut self) -> String {
        if self.unfinished_utf8_bytes.is_empty() {
            String::from("")
        } else {
            self.unfinished_utf8_bytes.clear();
            String::from(char::REPLACEMENT_CHARACTER)
        }
    }
}
