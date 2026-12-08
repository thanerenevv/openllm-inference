//! Chat prompt rendering from the model's own Jinja chat template.

use std::collections::BTreeMap;

use minijinja::{Environment, Value, context};

use crate::error::{Error, Result};

#[derive(Clone, Debug)]
pub struct Message {
    pub role: String,
    pub content: String,
}

impl Message {
    pub fn new(role: &str, content: &str) -> Message {
        Message { role: role.into(), content: content.into() }
    }
}

pub struct ChatTemplate {
    env: Environment<'static>,
    bos: String,
    eos: String,
}

impl ChatTemplate {
    pub fn new(source: &str, bos: &str, eos: &str) -> Result<ChatTemplate> {
        let mut env = Environment::new();
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", |msg: String| -> std::result::Result<Value, minijinja::Error> {
            Err(minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, msg))
        });
        env.add_function("strftime_now", |fmt: String| -> String { strftime_now(&fmt) });
        env.add_template_owned("chat", strip_hf_extensions(source)).map_err(|e| Error::Template(e.to_string()))?;
        Ok(ChatTemplate { env, bos: bos.into(), eos: eos.into() })
    }

    pub fn render(&self, messages: &[Message], add_generation_prompt: bool, enable_thinking: bool) -> Result<String> {
        let msgs: Vec<BTreeMap<&str, Value>> = messages
            .iter()
            .map(|m| {
                let mut b = BTreeMap::new();
                b.insert("role", Value::from(m.role.clone()));
                b.insert("content", Value::from(m.content.clone()));
                b
            })
            .collect();
        let tmpl = self.env.get_template("chat").map_err(|e| Error::Template(e.to_string()))?;
        tmpl.render(context! {
            messages => msgs,
            add_generation_prompt => add_generation_prompt,
            enable_thinking => enable_thinking,
            bos_token => self.bos.clone(),
            eos_token => self.eos.clone(),
        })
        .map_err(|e| Error::Template(format!("{e:#}")))
    }
}

/// Remove Hugging Face-only template tags that don't affect the rendered text:
/// `{% generation %}` / `{% endgeneration %}` mark assistant spans for training masks.
fn strip_hf_extensions(src: &str) -> String {
    let re = fancy_regex::Regex::new(r"\{%-?\s*(end)?generation\s*-?%\}").expect("static regex");
    re.replace_all(src, "").into_owned()
}

/// Local time formatted with the C library's strftime (templates use this for "today's date").
fn strftime_now(fmt: &str) -> String {
    let Ok(cfmt) = std::ffi::CString::new(fmt) else { return String::new() };
    // SAFETY: plain libc calls with valid pointers and a bounded output buffer.
    unsafe {
        let t = libc::time(std::ptr::null_mut());
        let mut tm: libc::tm = std::mem::zeroed();
        if libc::localtime_r(&t, &mut tm).is_null() {
            return String::new();
        }
        let mut buf = [0u8; 256];
        let n = libc::strftime(buf.as_mut_ptr() as *mut libc::c_char, buf.len(), cfmt.as_ptr(), &tm);
        String::from_utf8_lossy(&buf[..n]).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_chatml_template() {
        let src = "{{ bos_token }}{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content | trim }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
        let t = ChatTemplate::new(src, "<s>", "</s>").unwrap();
        let out = t.render(&[Message::new("user", " hi ")], true, true).unwrap();
        assert_eq!(out, "<s><|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n");
    }

    #[test]
    fn strips_generation_tags() {
        let t = ChatTemplate::new("a{%- generation -%}b{% endgeneration %}c", "", "").unwrap();
        assert_eq!(t.render(&[], false, false).unwrap(), "abc");
    }

    #[test]
    fn date_function_works() {
        assert_eq!(strftime_now("%Y").len(), 4);
    }

    #[test]
    fn template_errors_are_reported() {
        let t = ChatTemplate::new("{{ raise_exception('nope') }}", "", "").unwrap();
        assert!(t.render(&[], true, true).is_err());
    }
}
