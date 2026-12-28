use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;

const WORKING_DIRECTORY_PREFIXES: [&str; 3] = [
    "Primary working directory:",
    "Working directory:",
    "Current working directory:",
];
const SYSTEM_REMINDER_MARKER: &str = "<system-reminder>";
const SYSTEM_REMINDER_END_MARKER: &str = "</system-reminder>";
const ENVIRONMENT_CONTEXT_MARKER: &str = "<environment_context>";
const ENVIRONMENT_CONTEXT_END_MARKER: &str = "</environment_context>";
const CURRENT_WORKING_DIRECTORY_MARKER: &str = "<cwd>";
const CURRENT_WORKING_DIRECTORY_END_MARKER: &str = "</cwd>";

pub fn name_from_system(system: Option<&Value>) -> Option<String> {
    system.and_then(name_from_value)
}

pub fn name_from_request<'a>(
    system: Option<&Value>,
    message_contents: impl IntoIterator<Item = &'a Value>,
) -> Option<String> {
    name_from_system(system)
        .or_else(|| system.and_then(|value| name_from_environment_context(Some(value))))
        .or_else(|| {
            message_contents.into_iter().find_map(|content| {
                name_from_system_reminder(content)
                    .or_else(|| name_from_environment_context(Some(content)))
            })
        })
}

pub(crate) fn name_from_openai_request(request: &Value) -> Option<String> {
    name_from_environment_context(request.get("instructions"))
        .or_else(|| name_from_environment_messages(request.get("input")))
        .or_else(|| name_from_environment_messages(request.get("messages")))
        .or_else(|| name_from_system(request.get("instructions")))
        .or_else(|| name_from_role_messages(request.get("messages")))
        .or_else(|| name_from_role_messages(request.get("input")))
}

pub(crate) fn name_from_claude_session(session_id: Option<&str>) -> Option<String> {
    let session_id = session_id?.trim();
    if session_id.is_empty() {
        return None;
    }
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))?;
    name_from_claude_session_in_dir(session_id, &PathBuf::from(home).join(".claude/sessions"))
}

fn name_from_claude_session_in_dir(session_id: &str, dir: &Path) -> Option<String> {
    fs::read_dir(dir)
        .ok()?
        .filter_map(Result::ok)
        .find_map(|entry| {
            let path = entry.path();
            if path.extension().and_then(|extension| extension.to_str()) != Some("json") {
                return None;
            }
            let record: Value = serde_json::from_str(&fs::read_to_string(path).ok()?).ok()?;
            if record.get("sessionId").and_then(Value::as_str) != Some(session_id) {
                return None;
            }
            record
                .get("cwd")
                .and_then(Value::as_str)
                .and_then(normalize_working_directory)
                .and_then(|path| name_from_working_directory(&path))
        })
}

fn name_from_value(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => name_from_text(text),
        Value::Array(values) => values.iter().find_map(name_from_value),
        Value::Object(object) => object
            .get("text")
            .and_then(Value::as_str)
            .and_then(name_from_text)
            .or_else(|| object.get("content").and_then(name_from_value)),
        _ => None,
    }
}

fn name_from_system_reminder(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => name_from_complete_system_reminder(text),
        Value::Array(values) => values.iter().find_map(name_from_system_reminder),
        Value::Object(object) => {
            if object.get("type").and_then(Value::as_str) == Some("tool_result") {
                return None;
            }
            object
                .get("text")
                .and_then(Value::as_str)
                .and_then(name_from_complete_system_reminder)
                .or_else(|| object.get("content").and_then(name_from_system_reminder))
        }
        _ => None,
    }
}

fn name_from_complete_system_reminder(text: &str) -> Option<String> {
    let mut remaining = text;
    while let Some(start) = remaining.find(SYSTEM_REMINDER_MARKER) {
        let body = &remaining[start + SYSTEM_REMINDER_MARKER.len()..];
        let Some(end) = body.find(SYSTEM_REMINDER_END_MARKER) else {
            break;
        };
        if let Some(project) = name_from_text(&body[..end]) {
            return Some(project);
        }
        remaining = &body[end + SYSTEM_REMINDER_END_MARKER.len()..];
    }
    None
}

fn name_from_environment_messages(value: Option<&Value>) -> Option<String> {
    let value = value?;
    if value.is_string() {
        return name_from_environment_context(Some(value));
    }
    value.as_array()?.iter().rev().find_map(|message| {
        let object = message.as_object()?;
        if !matches!(
            object.get("role").and_then(Value::as_str),
            Some("system" | "developer" | "user")
        ) {
            return None;
        }
        name_from_environment_context(object.get("content").or_else(|| object.get("text")))
    })
}

fn name_from_environment_context(value: Option<&Value>) -> Option<String> {
    match value? {
        Value::String(text) => name_from_environment_context_text(text),
        Value::Array(values) => values
            .iter()
            .rev()
            .find_map(|value| name_from_environment_context(Some(value))),
        Value::Object(object) => object
            .get("text")
            .and_then(Value::as_str)
            .and_then(name_from_environment_context_text)
            .or_else(|| name_from_environment_context(object.get("content"))),
        _ => None,
    }
}

fn name_from_environment_context_text(text: &str) -> Option<String> {
    let mut remaining = text;
    while let Some(start) = remaining.find(ENVIRONMENT_CONTEXT_MARKER) {
        let body = &remaining[start + ENVIRONMENT_CONTEXT_MARKER.len()..];
        let Some(end) = body.find(ENVIRONMENT_CONTEXT_END_MARKER) else {
            break;
        };
        let context = &body[..end];
        let Some(cwd_start) = context.find(CURRENT_WORKING_DIRECTORY_MARKER) else {
            remaining = &body[end + ENVIRONMENT_CONTEXT_END_MARKER.len()..];
            continue;
        };
        let cwd = &context[cwd_start + CURRENT_WORKING_DIRECTORY_MARKER.len()..];
        if let Some(cwd_end) = cwd.find(CURRENT_WORKING_DIRECTORY_END_MARKER)
            && let Some(project) = normalize_working_directory(&cwd[..cwd_end])
                .and_then(|path| name_from_working_directory(&path))
        {
            return Some(project);
        }
        remaining = &body[end + ENVIRONMENT_CONTEXT_END_MARKER.len()..];
    }
    None
}

fn name_from_role_messages(value: Option<&Value>) -> Option<String> {
    value?.as_array()?.iter().rev().find_map(|message| {
        let object = message.as_object()?;
        let role = object.get("role").and_then(Value::as_str)?;
        if !matches!(role, "system" | "developer") {
            return None;
        }
        name_from_value(object.get("content")?)
    })
}

fn name_from_text(text: &str) -> Option<String> {
    text.lines()
        .find_map(working_directory_from_line)
        .and_then(|path| name_from_working_directory(&path))
}

fn working_directory_from_line(line: &str) -> Option<String> {
    let line = line.trim().strip_prefix("- ").unwrap_or(line.trim());
    WORKING_DIRECTORY_PREFIXES.iter().find_map(|prefix| {
        line.strip_prefix(prefix)
            .map(str::trim)
            .filter(|path| !path.is_empty())
            .and_then(normalize_working_directory)
    })
}

fn normalize_working_directory(path: &str) -> Option<String> {
    let mut path = path.trim().to_string();
    loop {
        let unwrapped = [('\'', '\''), ('"', '"'), ('`', '`'), ('(', ')')]
            .into_iter()
            .find_map(|(open, close)| {
                path.strip_prefix(open)
                    .and_then(|path| path.strip_suffix(close))
                    .map(str::trim)
            });
        let Some(unwrapped) = unwrapped else {
            break;
        };
        if unwrapped.is_empty() {
            return None;
        }
        path = unwrapped.to_string();
    }
    (!path.is_empty()).then_some(path)
}

fn name_from_working_directory(path: &str) -> Option<String> {
    let working_directory = Path::new(path);
    let repository_root = working_directory
        .ancestors()
        .find(|ancestor| ancestor.join(".git").exists());

    repository_root
        .and_then(repository_name)
        .or_else(|| path_name(working_directory))
}

fn repository_name(root: &Path) -> Option<String> {
    let git_marker = root.join(".git");
    if git_marker.is_dir() {
        return path_name(root);
    }

    let contents = std::fs::read_to_string(git_marker).ok()?;
    let git_dir = contents.trim().strip_prefix("gitdir:")?.trim();
    let git_dir = if Path::new(git_dir).is_absolute() {
        PathBuf::from(git_dir)
    } else {
        root.join(git_dir)
    };
    git_dir
        .ancestors()
        .find(|ancestor| ancestor.file_name().is_some_and(|name| name == ".git"))
        .and_then(Path::parent)
        .and_then(path_name)
        .or_else(|| path_name(root))
}

fn path_name(path: &Path) -> Option<String> {
    path.file_name()
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty())
        .map(str::to_string)
}

#[cfg(test)]
mod tests {
    use std::fs;

    use serde_json::json;
    use tempfile::tempdir;

    use super::*;

    #[test]
    fn reads_primary_working_directory_from_claude_code_system_blocks() {
        let root = tempdir().unwrap();
        fs::create_dir(root.path().join(".git")).unwrap();
        let system = json!([
            {
                "type": "text",
                "text": "x-anthropic-billing-header: cc_version=2.1.177.45c"
            },
            {
                "type": "text",
                "text": "You are a Claude agent, built on Anthropic's Claude Agent SDK.",
                "cache_control": {"type": "ephemeral"}
            },
            {
                "type": "text",
                "text": format!(
                    "\nYou are an interactive agent.\n\n# Environment\nYou have been invoked in the following environment: \n - Primary working directory: {}\n - Is a git repository: true",
                    root.path().display()
                ),
                "cache_control": {"type": "ephemeral"}
            }
        ]);

        assert_eq!(
            name_from_system(Some(&system)).as_deref(),
            root.path().file_name().and_then(|name| name.to_str())
        );
    }

    #[test]
    fn reads_legacy_working_directory_from_string_system_prompt() {
        let system = json!("<env>\nWorking directory: /home/user/example\n</env>");

        assert_eq!(name_from_system(Some(&system)).as_deref(), Some("example"));
    }

    #[test]
    fn reads_working_directory_from_message_system_reminder() {
        let content = json!([
            {"type": "text", "text": "hello"},
            {"type": "text", "text": "<system-reminder>\n# Environment\n - Primary working directory: /home/user/example\n</system-reminder>"}
        ]);

        assert_eq!(
            name_from_request(None, [&content]).as_deref(),
            Some("example")
        );
    }

    #[test]
    fn reads_project_from_message_environment_context() {
        let content = json!([
            {
                "type": "text",
                "text": "<environment_context>\n<cwd>/home/user/example</cwd>\n<shell>zsh</shell>\n</environment_context>"
            }
        ]);

        assert_eq!(
            name_from_request(None, [&content]).as_deref(),
            Some("example")
        );
    }

    #[test]
    fn ignores_working_directory_text_in_regular_messages() {
        let content = json!([{"type": "text", "text": "Working directory: /home/user/incorrect"}]);

        assert_eq!(name_from_request(None, [&content]), None);
    }

    #[test]
    fn reads_project_from_openai_responses_instructions() {
        let request = json!({
            "instructions": "# Environment\n- Working directory: /home/user/responses",
            "input": "Working directory: /home/user/user-text"
        });

        assert_eq!(
            name_from_openai_request(&request).as_deref(),
            Some("responses")
        );
    }

    #[test]
    fn reads_project_from_openai_system_and_developer_messages_only() {
        let request = json!({
            "messages": [
                {"role": "user", "content": "Working directory: /home/user/user-text"},
                {"role": "developer", "content": "Current working directory: /home/user/developer"}
            ]
        });

        assert_eq!(
            name_from_openai_request(&request).as_deref(),
            Some("developer")
        );
    }

    #[test]
    fn reads_latest_codex_environment_from_responses_user_input() {
        let request = json!({
            "instructions": "Working directory: /projects/old-instructions",
            "input": [
                {"role": "user", "content": "<environment_context><cwd>/projects/old</cwd></environment_context>"},
                {"role": "user", "content": [{"type": "input_text", "text": "<environment_context>\n<cwd>/projects/current (copy)</cwd>\n<shell>zsh</shell>\n</environment_context>"}]},
                {"role": "assistant", "content": "<environment_context><cwd>/projects/assistant</cwd></environment_context>"},
                {"type": "function_call_output", "output": "<environment_context><cwd>/projects/tool</cwd></environment_context>"},
                {"role": "user", "content": "Working directory: /projects/example"}
            ]
        });

        assert_eq!(
            name_from_openai_request(&request).as_deref(),
            Some("current (copy)")
        );
    }

    #[test]
    fn reads_codex_environment_in_chat_messages_and_instructions() {
        let environment = "<environment_context><cwd>/projects/codex</cwd></environment_context>";
        for request in [
            json!({"instructions": environment}),
            json!({"messages": [{"role": "user", "content": environment}]}),
            json!({"input": [{"role": "developer", "content": [{"type": "input_text", "text": environment}]}]}),
        ] {
            assert_eq!(name_from_openai_request(&request).as_deref(), Some("codex"));
        }
    }

    #[test]
    fn only_reads_directory_inside_a_complete_system_reminder() {
        let content = json!(
            "Working directory: /projects/outside\n<system-reminder>\nWorking directory: /projects/inside\n</system-reminder>\nWorking directory: /projects/after"
        );
        assert_eq!(
            name_from_request(None, [&content]).as_deref(),
            Some("inside")
        );

        for content in [
            json!(
                "<system-reminder>unrelated reminder</system-reminder>\nWorking directory: /projects/outside"
            ),
            json!("<system-reminder>\nWorking directory: /projects/incomplete"),
            json!([{"type": "tool_result", "content": "<system-reminder>\nWorking directory: /projects/tool\n</system-reminder>"}]),
        ] {
            assert_eq!(name_from_request(None, [&content]), None);
        }
    }

    #[test]
    fn ignores_plain_user_paths_and_incomplete_codex_environment() {
        for content in [
            "Working directory: /projects/example",
            "<cwd>/projects/example</cwd>",
            "<environment_context><cwd>/projects/incomplete</cwd>",
            "<environment_context><cwd>/projects/incomplete</environment_context>",
        ] {
            let request = json!({"input": [{"role": "user", "content": content}]});
            assert_eq!(name_from_openai_request(&request), None, "{content}");
        }
    }

    #[test]
    fn removes_matching_path_wrappers_before_resolving_project() {
        for (text, expected) in [
            (
                "Working directory: (/home/user/parenthesized)",
                "parenthesized",
            ),
            ("Working directory: `/home/user/backticked`", "backticked"),
            ("Working directory: '/home/user/quoted'", "quoted"),
            (
                "Working directory: \"/home/user/double-quoted\"",
                "double-quoted",
            ),
            ("Working directory: (`/home/user/nested`)", "nested"),
            (
                "Working directory: /home/user/project (copy)",
                "project (copy)",
            ),
        ] {
            assert_eq!(
                name_from_system(Some(&json!(text))).as_deref(),
                Some(expected),
                "{text}"
            );
        }
    }

    #[test]
    fn ignores_empty_or_relative_directory_metadata() {
        for path in ["", "()", "''", "\"\"", "``", "( )"] {
            assert_eq!(
                name_from_system(Some(&json!(format!("Working directory: {path}")))),
                None,
                "{path}"
            );
        }
        assert_eq!(
            name_from_system(Some(&json!("Working directory: example"))).as_deref(),
            Some("example")
        );
    }

    #[test]
    fn resolves_linked_worktree_to_main_repository_name() {
        let temp = tempdir().unwrap();
        let main = temp.path().join("project");
        let worktree = temp.path().join("worktrees").join("feature");
        let git_dir = main.join(".git").join("worktrees").join("feature");
        fs::create_dir_all(&git_dir).unwrap();
        fs::create_dir_all(&worktree).unwrap();
        fs::write(
            worktree.join(".git"),
            format!("gitdir: {}\n", git_dir.display()),
        )
        .unwrap();

        assert_eq!(
            name_from_working_directory(worktree.to_str().unwrap()).as_deref(),
            Some("project")
        );
    }

    #[test]
    fn returns_none_without_working_directory_metadata() {
        assert_eq!(name_from_system(Some(&json!("instructions"))), None);
        assert_eq!(name_from_system(None), None);
    }

    #[test]
    fn reads_project_from_matching_claude_session_record() {
        let temp = tempdir().unwrap();
        let project = temp.path().join("g2APU");
        fs::create_dir_all(project.join(".git")).unwrap();
        fs::write(
            temp.path().join("52828.json"),
            serde_json::to_vec(&json!({
                "sessionId": "claude-session",
                "cwd": project,
            }))
            .unwrap(),
        )
        .unwrap();

        assert_eq!(
            name_from_claude_session_in_dir("claude-session", temp.path()).as_deref(),
            Some("g2APU")
        );
    }

    #[test]
    fn ignores_unrelated_or_invalid_claude_session_records() {
        let temp = tempdir().unwrap();
        fs::write(temp.path().join("invalid.json"), "not-json").unwrap();
        fs::write(
            temp.path().join("other.json"),
            serde_json::to_vec(&json!({
                "sessionId": "other-session",
                "cwd": "/projects/other",
            }))
            .unwrap(),
        )
        .unwrap();

        assert_eq!(
            name_from_claude_session_in_dir("claude-session", temp.path()),
            None
        );
    }
}
