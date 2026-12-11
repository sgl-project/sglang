//! Inspect checkpoint Jinja once when loading the formatter.

use std::collections::{HashMap, HashSet};

use minijinja::machinery::{ast, parse};
use serde_json::Value;

use super::thinking::{
    PreprocessedJinja, for_each_call_expr, for_each_expr_child, for_each_stmt_body,
    for_each_stmt_expr, preprocess_hf_jinja,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// Sequence whose elements are containers (`messages`, `tools`, `documents`, `*.tool_calls`, `*.tools`).
    ListOfContainers,
    /// Sequence literal of scalars (printing the list differs from Python, iterating yields scalars).
    List,
    /// Mapping container (`message`, `tool`, `function`, `parameters`, `arguments`, `properties`, `{...}`).
    Mapping,
}

impl Kind {
    fn join(a: Option<Self>, b: Option<Self>) -> Option<Self> {
        match (a, b) {
            (Some(Self::ListOfContainers), _) | (_, Some(Self::ListOfContainers)) => {
                Some(Self::ListOfContainers)
            }
            (Some(Self::Mapping), _) | (_, Some(Self::Mapping)) => Some(Self::Mapping),
            (Some(Self::List), _) | (_, Some(Self::List)) => Some(Self::List),
            (None, None) => None,
        }
    }

    fn field(name: &str) -> Option<Self> {
        match name {
            "tool_calls" | "tools" => Some(Self::ListOfContainers),
            "function" | "parameters" | "arguments" | "properties" => Some(Self::Mapping),
            _ => None,
        }
    }
}

#[derive(Clone, Default)]
pub(super) struct TemplateFormat {
    pub content_parts: Option<bool>,
    prints_container: bool,
    displayed_names: HashSet<String>,
}

impl TemplateFormat {
    pub fn inspect(template: &str) -> Self {
        let mut format = Self::default();
        let media = ["image", "audio", "video", "vision"]
            .iter()
            .any(|keyword| template.contains(keyword));
        let Some(PreprocessedJinja::Source(src)) = preprocess_hf_jinja(template, false) else {
            format.content_parts = media.then_some(true);
            format.prints_container = true;
            return format;
        };
        let Ok(tree) = parse(
            &src,
            "chat_template",
            Default::default(),
            Default::default(),
        ) else {
            // Fail closed when the template cannot be parsed: decline strict
            // rendering instead of optimistically allowing bare containers.
            format.content_parts = media.then_some(true);
            format.prints_container = true;
            return format;
        };
        let mut inspector = Inspector::new(media);
        inspector.walk_stmt(&tree);
        inspector.format.content_parts = Some(inspector.parts);
        inspector.format
    }

    /// Dynamo stringifies bare containers differently from Python. Explicit
    /// serialization such as `|tojson` does not use that display operation.
    pub fn displays_container(&self, kwargs: &HashMap<String, Value>) -> bool {
        self.prints_container
            || self
                .displayed_names
                .iter()
                .any(|name| matches!(kwargs.get(name), Some(Value::Object(_) | Value::Array(_))))
    }
}

/// Python's `detect_jinja_template_content_format` for model-specific callers.
pub(super) fn takes_content_parts(template: &str) -> Option<bool> {
    TemplateFormat::inspect(template).content_parts
}

struct Inspector<'a> {
    format: TemplateFormat,
    parts: bool,
    /// Lexical bindings: `Some(kind)` for known containers, `None` for local scalars.
    env: HashMap<&'a str, Option<Kind>>,
    /// Active type guards keyed by dot path: `true` = proven scalar, `false` = proven not mapping.
    guards: HashMap<String, bool>,
}

impl<'a> Inspector<'a> {
    fn new(media: bool) -> Self {
        Self {
            format: TemplateFormat::default(),
            parts: media,
            env: HashMap::from([
                ("messages", Some(Kind::ListOfContainers)),
                ("tools", Some(Kind::ListOfContainers)),
                ("documents", Some(Kind::ListOfContainers)),
            ]),
            guards: HashMap::new(),
        }
    }

    fn is_guarded(&self, path: &str, kind: Kind) -> bool {
        self.guards
            .get(path)
            .is_some_and(|&scalar| scalar || kind == Kind::Mapping)
    }

    fn bind_target(&mut self, target: &ast::Expr<'a>, kind: Option<Kind>) {
        match target {
            ast::Expr::Var(var) => {
                self.guards
                    .retain(|path, _| path.split('.').next() != Some(var.id));
                self.env.insert(var.id, kind);
            }
            ast::Expr::List(list) => list.items.iter().for_each(|e| self.bind_target(e, None)),
            _ => {}
        }
    }

    fn with_scope(&mut self, f: impl FnOnce(&mut Self)) {
        let saved = (self.env.clone(), self.guards.clone());
        f(self);
        (self.env, self.guards) = saved;
    }

    fn with_guard<R>(
        &mut self,
        cond: &ast::Expr<'a>,
        branch: bool,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        let saved = self.guards.clone();
        collect_guards(cond, branch, &mut self.guards);
        let out = f(self);
        self.guards = saved;
        out
    }

    fn walk_stmts(&mut self, body: &[ast::Stmt<'a>]) {
        body.iter().for_each(|stmt| self.walk_stmt(stmt));
    }

    fn walk_macro(&mut self, decl: &ast::Macro<'a>) {
        decl.defaults.iter().for_each(|e| self.scan_expr(e));
        self.with_scope(|s| {
            decl.args.iter().for_each(|arg| s.bind_target(arg, None));
            s.walk_stmts(&decl.body);
        });
    }

    fn walk_stmt(&mut self, stmt: &ast::Stmt<'a>) {
        use ast::Stmt;
        match stmt {
            Stmt::Template(node) => self.walk_stmts(&node.children),
            Stmt::ForLoop(node) => {
                self.parts |= is_content_access(&node.iter);
                self.scan_expr(&node.iter);
                let item = (self.expr_kind(&node.iter) == Some(Kind::ListOfContainers))
                    .then_some(Kind::Mapping);
                self.with_scope(|s| {
                    s.bind_target(&node.target, item);
                    node.filter_expr.iter().for_each(|f| s.scan_expr(f));
                    s.walk_stmts(&node.body);
                });
                self.with_scope(|s| s.walk_stmts(&node.else_body));
            }
            Stmt::Set(node) => {
                self.scan_expr(&node.expr);
                let kind = self.expr_kind(&node.expr);
                self.bind_target(&node.target, kind);
            }
            Stmt::SetBlock(node) => {
                node.filter.iter().for_each(|f| self.scan_expr(f));
                self.with_scope(|s| s.walk_stmts(&node.body));
                self.bind_target(&node.target, None);
            }
            Stmt::WithBlock(node) => {
                let bindings: Vec<_> = node
                    .assignments
                    .iter()
                    .map(|(target, expr)| {
                        self.scan_expr(expr);
                        (target, self.expr_kind(expr))
                    })
                    .collect();
                self.with_scope(|s| {
                    bindings
                        .into_iter()
                        .for_each(|(target, kind)| s.bind_target(target, kind));
                    s.walk_stmts(&node.body);
                });
            }
            Stmt::IfCond(node) => {
                self.scan_expr(&node.expr);
                let (base_env, base_guards) = (self.env.clone(), self.guards.clone());
                collect_guards(&node.expr, true, &mut self.guards);
                self.walk_stmts(&node.true_body);
                let t_env = std::mem::replace(&mut self.env, base_env);
                let t_guards = std::mem::replace(&mut self.guards, base_guards);
                collect_guards(&node.expr, false, &mut self.guards);
                self.walk_stmts(&node.false_body);
                self.merge_branches(t_env, &t_guards);
            }
            Stmt::EmitExpr(node) => {
                self.check_displayed(&node.expr);
                self.scan_expr(&node.expr);
            }
            Stmt::Macro(node) => self.walk_macro(node),
            Stmt::CallBlock(node) => {
                for_each_call_expr(&node.call, &mut |e| self.scan_expr(e));
                self.walk_macro(&node.macro_decl);
            }
            _ => {
                for_each_stmt_expr(stmt, &mut |e| self.scan_expr(e));
                for_each_stmt_body(stmt, &mut |body| self.with_scope(|s| s.walk_stmts(body)));
            }
        }
    }

    fn merge_branches(
        &mut self,
        t_env: HashMap<&'a str, Option<Kind>>,
        t_guards: &HashMap<String, bool>,
    ) {
        let effective = |env: &HashMap<&'a str, Option<Kind>>,
                         guards: &HashMap<String, bool>,
                         name: &'a str| {
            env.get(name).copied().map(|kind| {
                kind.filter(|&k| {
                    !guards
                        .get(name)
                        .is_some_and(|&scalar| scalar || k == Kind::Mapping)
                })
            })
        };
        let names: HashSet<&'a str> = t_env.keys().chain(self.env.keys()).copied().collect();
        let mut merged = HashMap::new();
        for name in names {
            match (
                effective(&t_env, t_guards, name),
                effective(&self.env, &self.guards, name),
            ) {
                (Some(a), Some(b)) => {
                    merged.insert(name, Kind::join(a, b));
                }
                (Some(Some(k)), None) | (None, Some(Some(k))) => {
                    merged.insert(name, Some(k));
                }
                _ => {}
            }
        }
        self.env = merged;
        self.guards.retain(|path, f_scalar| {
            t_guards.get(path).is_some_and(|&t_scalar| {
                *f_scalar &= t_scalar;
                true
            })
        });
    }

    fn expr_kind(&mut self, expr: &ast::Expr<'a>) -> Option<Kind> {
        use ast::{CallArg, Expr};
        let kind = match expr {
            Expr::Map(_) => Some(Kind::Mapping),
            Expr::List(node) => Some(
                if node.items.iter().any(|item| self.expr_kind(item).is_some()) {
                    Kind::ListOfContainers
                } else {
                    Kind::List
                },
            ),
            Expr::Var(var) => self.env.get(var.id).copied().flatten(),
            Expr::Slice(node) => self.expr_kind(&node.expr),
            Expr::GetAttr(node) => (self.expr_kind(&node.expr) == Some(Kind::Mapping))
                .then(|| Kind::field(node.name))
                .flatten(),
            Expr::GetItem(node) => match self.expr_kind(&node.expr)? {
                Kind::ListOfContainers => Some(Kind::Mapping),
                Kind::Mapping => match &node.subscript_expr {
                    Expr::Const(key) => key.value.as_str().and_then(Kind::field),
                    _ => None,
                },
                Kind::List => None,
            },
            Expr::Filter(node) => {
                let inner = node.expr.as_ref().and_then(|e| self.expr_kind(e));
                match node.name {
                    "reverse" | "sort" | "list" | "unique" => inner,
                    "default" | "d" => {
                        let fallback = node.args.iter().find_map(|arg| match arg {
                            CallArg::Pos(e) => self.expr_kind(e),
                            _ => None,
                        });
                        Kind::join(inner, fallback)
                    }
                    "first" | "last" => {
                        (inner == Some(Kind::ListOfContainers)).then_some(Kind::Mapping)
                    }
                    _ => None,
                }
            }
            Expr::IfExpr(node) => {
                let t = self.with_guard(&node.test_expr, true, |s| s.expr_kind(&node.true_expr));
                let f = node
                    .false_expr
                    .as_ref()
                    .and_then(|e| self.with_guard(&node.test_expr, false, |s| s.expr_kind(e)));
                Kind::join(t, f)
            }
            _ => None,
        }?;
        if expr_path(expr).is_some_and(|path| self.is_guarded(&path, kind)) {
            None
        } else {
            Some(kind)
        }
    }

    fn check_displayed(&mut self, expr: &ast::Expr<'a>) {
        use ast::{BinOpKind, Expr};
        if self.expr_kind(expr).is_some() {
            self.format.prints_container = true;
            return;
        }
        match expr {
            Expr::Var(name) => {
                if !self.env.contains_key(name.id) && self.guards.get(name.id) != Some(&true) {
                    self.format.displayed_names.insert(name.id.to_owned());
                }
            }
            Expr::BinOp(op) if matches!(op.op, BinOpKind::Concat) => {
                self.check_displayed(&op.left);
                self.check_displayed(&op.right);
            }
            Expr::Filter(filter)
                if matches!(
                    filter.name,
                    "string"
                        | "trim"
                        | "strip"
                        | "safe"
                        | "escape"
                        | "e"
                        | "lower"
                        | "upper"
                        | "title"
                        | "capitalize"
                        | "default"
                        | "d"
                ) =>
            {
                if let Some(inner) = filter.expr.as_ref() {
                    self.check_displayed(inner);
                }
            }
            Expr::IfExpr(node) => {
                self.with_guard(&node.test_expr, true, |s| {
                    s.check_displayed(&node.true_expr);
                });
                if let Some(false_expr) = node.false_expr.as_ref() {
                    self.with_guard(&node.test_expr, false, |s| s.check_displayed(false_expr));
                }
            }
            _ => {}
        }
    }

    fn scan_expr(&mut self, expr: &ast::Expr<'a>) {
        use ast::{BinOpKind, Expr};
        match expr {
            Expr::IfExpr(node) => {
                self.scan_expr(&node.test_expr);
                self.with_guard(&node.test_expr, true, |s| s.scan_expr(&node.true_expr));
                if let Some(false_expr) = node.false_expr.as_ref() {
                    self.with_guard(&node.test_expr, false, |s| s.scan_expr(false_expr));
                }
                return;
            }
            Expr::BinOp(op) if matches!(op.op, BinOpKind::Concat) => {
                self.check_displayed(&op.left);
                self.check_displayed(&op.right);
            }
            Expr::Filter(filter) if filter.name == "string" => {
                if let Some(inner) = filter.expr.as_ref() {
                    self.check_displayed(inner);
                }
            }
            _ => {}
        }
        for_each_expr_child(expr, &mut |child| self.scan_expr(child));
    }
}

fn expr_path(expr: &ast::Expr<'_>) -> Option<String> {
    let mut segments = Vec::new();
    let mut current = expr;
    loop {
        match current {
            ast::Expr::Var(var) => {
                segments.push(var.id.to_owned());
                segments.reverse();
                return Some(segments.join("."));
            }
            ast::Expr::GetAttr(node) => {
                segments.push(node.name.to_owned());
                current = &node.expr;
            }
            ast::Expr::GetItem(node) => {
                let ast::Expr::Const(key) = &node.subscript_expr else {
                    return None;
                };
                segments.push(key.value.as_str()?.to_owned());
                current = &node.expr;
            }
            _ => return None,
        }
    }
}

fn collect_guards(cond: &ast::Expr<'_>, branch: bool, out: &mut HashMap<String, bool>) {
    use ast::{BinOpKind, Expr, UnaryOpKind};
    match cond {
        Expr::UnaryOp(op) if matches!(op.op, UnaryOpKind::Not) => {
            collect_guards(&op.expr, !branch, out);
        }
        Expr::BinOp(op) if branch && matches!(op.op, BinOpKind::ScAnd) => {
            collect_guards(&op.left, true, out);
            collect_guards(&op.right, true, out);
        }
        Expr::BinOp(op) if !branch && matches!(op.op, BinOpKind::ScOr) => {
            collect_guards(&op.left, false, out);
            collect_guards(&op.right, false, out);
        }
        Expr::Test(test)
            if branch
                && matches!(
                    test.name,
                    "string" | "number" | "integer" | "float" | "boolean" | "none" | "undefined"
                ) =>
        {
            if let Some(path) = expr_path(&test.expr) {
                out.insert(path, true);
            }
        }
        Expr::Test(test) if !branch && matches!(test.name, "mapping" | "iterable") => {
            if let Some(path) = expr_path(&test.expr) {
                let scalar = test.name == "iterable";
                out.entry(path)
                    .and_modify(|existing| *existing |= scalar)
                    .or_insert(scalar);
            }
        }
        _ => {}
    }
}

/// Python recognizes `message.content`, `msg.content`, and `m.content`, with
/// item access, filters, tests, and slices around the loop iterable.
fn is_content_access(expr: &ast::Expr<'_>) -> bool {
    use ast::Expr;
    let is_message = |expr: &Expr<'_>| matches!(expr, Expr::Var(var) if ["message", "msg", "m"].contains(&var.id));
    match expr {
        Expr::Filter(node) => node.expr.as_ref().is_some_and(is_content_access),
        Expr::Test(node) => is_content_access(&node.expr),
        Expr::Slice(node) => is_content_access(&node.expr),
        Expr::GetAttr(node) => node.name == "content" && is_message(&node.expr),
        Expr::GetItem(node) => {
            is_message(&node.expr)
                && matches!(&node.subscript_expr, Expr::Const(key) if key.value.as_str() == Some("content"))
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use serde_json::{Value, json};

    use super::TemplateFormat;

    #[test]
    fn hf_generation_and_loopcontrols_parse_and_detect_containers() {
        let safe = TemplateFormat::inspect(
            "{% for m in messages %}{% generation %}{{ m.content }}{% endgeneration %}{% break %}{% endfor %}",
        );
        assert_eq!(safe.content_parts, Some(false));
        assert!(!safe.displays_container(&HashMap::new()));

        let unsafe_gen =
            TemplateFormat::inspect("{% generation %}{{ messages[0] }}{% endgeneration %}");
        assert!(unsafe_gen.displays_container(&HashMap::new()));

        // Parse failure must fail closed rather than allowing bare containers.
        let unparseable = TemplateFormat::inspect("{% unknown_tag %}{{ messages[0] }}");
        assert_eq!(unparseable.content_parts, None);
        assert!(unparseable.displays_container(&HashMap::new()));
    }

    #[test]
    fn detects_container_aliases_slices_fields_concat_string_first_last_and_do() {
        let empty = HashMap::new();
        for template in [
            "{% set m = messages[0] %}{{ m }}",
            "{{ messages[idx] }}",
            "{{ messages | first }}",
            "{{ messages | last }}",
            "{% for m in messages[1:] %}{{ m }}{% endfor %}",
            "{% for m in messages %}{{ m.tool_calls }}{% endfor %}",
            "{% for m in messages %}{% for tc in m.tool_calls %}{{ tc.function.arguments }}{% endfor %}{% endfor %}",
            "{{ '' ~ messages }}",
            "{% set s = '' ~ messages %}{{ s }}",
            "{{ messages | string }}",
            "{% set out = [] %}{% do out.append('' ~ messages) %}",
            "{% if cond %}{% set m = messages[0] %}{% endif %}{{ m }}",
        ] {
            let fmt = TemplateFormat::inspect(template);
            assert!(fmt.displays_container(&empty), "should decline: {template}");
        }

        // Scalar field access, dict key iteration, guarded string checks,
        // lexical scope reuse, dynamic dict keys, and explicit tojson stay allowed.
        for template in [
            "{{ messages[0]['content'] }}",
            "{% for m in messages[1:] %}{{ m.role }}:{{ m.content }}{% endfor %}",
            "{{ messages | tojson }}",
            "{% for m in messages %}{% for tc in m.tool_calls %}{{ tc.function.arguments | tojson }}{% endfor %}{% endfor %}",
            // Official Qwen2.5/Qwen3 `is string` guard.
            "{% for m in messages %}{% for tc in m.tool_calls %}{% if tc.function is defined %}{% set tc = tc.function %}{% endif %}{% if tc.arguments is string %}{{ tc.arguments }}{% else %}{{ tc.arguments | tojson }}{% endif %}{% endfor %}{% endfor %}",
            // DeepSeek R1/V3 inline `if ... is string else ... | tojson`.
            "{% for m in messages %}{% for tc in m.tool_calls %}{% set a = tc['function']['arguments'] if tc['function']['arguments'] is string else tc['function']['arguments'] | tojson %}{{ a }}{% endfor %}{% endfor %}",
            // Single-branch `is mapping` guard normalizing an alias to JSON.
            "{% for m in messages %}{% for tc in m.tool_calls %}{% set a = tc.function.arguments %}{% if a is mapping %}{% set a = a | tojson %}{% endif %}{{ a }}{% endfor %}{% endfor %}",
            // Iterating a dict yields string keys, not containers.
            "{% for m in messages %}{% for tc in m.tool_calls %}{% for k in tc.function.arguments %}{{ k }}={{ tc.function.arguments[k] | tojson }}{% endfor %}{% endfor %}{% endfor %}",
            // Iterating a scalar list literal yields scalars.
            "{% for role in ['system', 'user'] %}{{ role }}{% endfor %}",
            // Dynamic dict key lookup and lexical scope / macro parameter isolation.
            "{% for m in messages %}{{ m[key] }}{% endfor %}",
            "{% macro show(item) %}{{ item }}{% endmacro %}{% for item in messages %}{{ item.content }}{% endfor %}",
            "{% for m in messages %}{{ m.content }}{% endfor %}{% set m = 'ok' %}{{ m }}",
        ] {
            let fmt = TemplateFormat::inspect(template);
            assert!(!fmt.displays_container(&empty), "should allow: {template}");
        }

        // Container kwarg via concat / string filter is caught dynamically.
        let concat_kw = TemplateFormat::inspect("{{ '' ~ deployment }}");
        assert!(
            !concat_kw.displays_container(&HashMap::from([("deployment".into(), json!("ok"))]))
        );
        assert!(
            concat_kw
                .displays_container(&HashMap::from([("deployment".into(), json!({"a": true}))]))
        );
    }

    #[test]
    fn allows_real_deepseek_llama_and_qwen_tool_templates() {
        let empty = HashMap::new();
        let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        for rel in [
            "examples/chat_template/tool_chat_template_deepseekr1.jinja",
            "examples/chat_template/tool_chat_template_deepseekv3.jinja",
            "examples/chat_template/tool_chat_template_deepseekv31.jinja",
            "examples/chat_template/tool_chat_template_llama3.1_json.jinja",
            "examples/chat_template/tool_chat_template_llama4_pythonic.jinja",
        ] {
            let source = std::fs::read_to_string(repo_root.join(rel)).unwrap();
            let fmt = TemplateFormat::inspect(&source);
            assert!(
                !fmt.displays_container(&empty),
                "real tool template must not be falsely declined: {rel}"
            );
        }
        let qwen35_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/parity/qwen3.5-9b.json");
        if qwen35_path.exists() {
            let qwen35: Value =
                serde_json::from_str(&std::fs::read_to_string(&qwen35_path).unwrap()).unwrap();
            let qwen35_fmt = TemplateFormat::inspect(qwen35["chat_template"].as_str().unwrap());
            assert!(!qwen35_fmt.displays_container(&empty));
        }
    }
}
