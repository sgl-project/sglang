//! The literal defaults on request variables, as in
//! `template_detection.py::_has_toggle_default_assignment`.

use std::borrow::Cow;

use minijinja::machinery::{Token, ast, parse, tokenize};
use minijinja::value::ValueKind;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScopeTag {
    Generation,
    With,
}

pub(in crate::render) enum PreprocessedJinja<'a> {
    Source(Cow<'a, str>),
    DoTag,
}

/// Rewrite HF `{% generation %}` blocks to `{% with %}` and elide Jinja2
/// `loopcontrols` (`{% break %}` / `{% continue %}`) so MiniJinja can parse
/// the template AST. When `stop_on_do` is true, returns `PreprocessedJinja::DoTag`
/// on `{% do %}` (matching `template_detection.py`, which omits the `do` extension).
/// Returns `None` on malformed rewritten tags or mismatched/unclosed
/// `generation`/`with` blocks so callers fail closed.
pub(in crate::render) fn preprocess_hf_jinja(
    source: &str,
    stop_on_do: bool,
) -> Option<PreprocessedJinja<'_>> {
    let mut rewritten = String::new();
    let mut copied_until = 0;
    let mut scope_stack = Vec::new();
    let mut tokens = tokenize(source, false, Default::default(), Default::default()).peekable();
    while let Some(token) = tokens.next() {
        let (Token::BlockStart, block_start_span) = token.ok()? else {
            continue;
        };
        let Some(Ok((Token::Ident(tag), span))) = tokens.peek() else {
            continue;
        };
        let tag = *tag;
        let start = span.start_offset as usize;
        let end = span.end_offset as usize;
        let replacement = match tag {
            "do" if stop_on_do => return Some(PreprocessedJinja::DoTag),
            "with" => {
                scope_stack.push(ScopeTag::With);
                continue;
            }
            "endwith" => {
                if scope_stack.pop() != Some(ScopeTag::With) {
                    return None;
                }
                continue;
            }
            "generation" => {
                scope_stack.push(ScopeTag::Generation);
                Some("with")
            }
            "endgeneration" => {
                if scope_stack.pop() != Some(ScopeTag::Generation) {
                    return None;
                }
                Some("endwith")
            }
            // Strip Jinja2 `loopcontrols` tags so MiniJinja can parse the AST.
            "break" | "continue" => None,
            _ => continue,
        };
        tokens.next();
        let Some(Ok((Token::BlockEnd, block_end_span))) = tokens.peek() else {
            return None;
        };
        let block_end = block_end_span.end_offset as usize;
        // Lexer spans keep tag-like text inside constants, comments and raw blocks intact.
        if let Some(replacement) = replacement {
            rewritten.push_str(source.get(copied_until..start)?);
            rewritten.push_str(replacement);
            copied_until = end;
        } else {
            rewritten.push_str(source.get(copied_until..block_start_span.start_offset as usize)?);
            copied_until = block_end;
        }
    }
    if !scope_stack.is_empty() {
        return None;
    }
    let out = if copied_until == 0 {
        Cow::Borrowed(source)
    } else {
        rewritten.push_str(source.get(copied_until..)?);
        Cow::Owned(rewritten)
    };
    Some(PreprocessedJinja::Source(out))
}

fn toggle_index(name: &str) -> Option<usize> {
    match name {
        "thinking" => Some(0),
        "enable_thinking" => Some(1),
        _ => None,
    }
}

#[derive(Default)]
struct ToggleDefaults {
    guarded: Option<bool>,
    filters: [bool; 2],
}

impl ToggleDefaults {
    fn has(&self, enabled: bool) -> bool {
        if let Some(default) = self.guarded {
            return default == enabled;
        }
        self.filters[usize::from(enabled)]
    }
}

#[derive(Default)]
pub(super) struct DefaultFilters {
    toggles: [ToggleDefaults; 2],
}

impl DefaultFilters {
    pub(super) fn parse(source: &str) -> Option<Self> {
        let source = match preprocess_hf_jinja(source, true)? {
            PreprocessedJinja::DoTag => return Some(Self::default()),
            PreprocessedJinja::Source(source) => source,
        };
        let tree = parse(
            &source,
            "chat_template",
            Default::default(),
            Default::default(),
        )
        .ok()?;
        let mut defaults = Self::default();
        let mut writes = [0usize; 2];
        walk_stmt(&tree, &mut |stmt| {
            count_store_writes(stmt, &mut writes);
            for_each_stmt_expr(stmt, &mut |expr| {
                walk_expr(expr, &mut |node| {
                    if let ast::Expr::Filter(filter) = node {
                        defaults.record(filter);
                    }
                });
            });
        });
        record_guarded_defaults(&tree, writes, &mut defaults.toggles);
        Some(defaults)
    }

    pub(super) fn has(&self, key: &str, enabled: bool) -> bool {
        toggle_index(key).is_some_and(|idx| self.toggles[idx].has(enabled))
    }

    fn record(&mut self, filter: &ast::Filter<'_>) {
        use ast::{CallArg, Expr};
        if !matches!(filter.name, "default" | "d")
            || filter
                .args
                .iter()
                .any(|arg| matches!(arg, CallArg::PosSplat(_) | CallArg::KwargSplat(_)))
        {
            return;
        }
        let Some(Expr::Var(var)) = &filter.expr else {
            return;
        };
        let Some(idx) = toggle_index(var.id) else {
            return;
        };
        let mut positional = filter.args.iter().filter_map(|arg| match arg {
            CallArg::Pos(expr) => Some(expr),
            _ => None,
        });
        let Some(Expr::Const(default)) = positional.next() else {
            return;
        };
        if default.value.kind() != ValueKind::Bool {
            return;
        }
        let boolean_arg = positional.next().or_else(|| {
            filter.args.iter().rev().find_map(|arg| match arg {
                CallArg::Kwarg("boolean", expr) => Some(expr),
                _ => None,
            })
        });
        let boolean_mode = match boolean_arg {
            None => false,
            Some(Expr::Const(value)) => value.value.is_true(),
            _ => return,
        };
        let enabled = default.value.is_true();
        if !(enabled && boolean_mode) {
            self.toggles[idx].filters[usize::from(enabled)] = true;
        }
    }
}

fn for_each_stmt_expr<'a>(stmt: &ast::Stmt<'a>, visit: &mut impl FnMut(&ast::Expr<'a>)) {
    use ast::Stmt;
    match stmt {
        Stmt::ForLoop(node) => {
            visit(&node.iter);
            node.filter_expr.iter().for_each(&mut *visit);
        }
        Stmt::IfCond(node) => visit(&node.expr),
        Stmt::WithBlock(node) => node.assignments.iter().for_each(|(_, e)| visit(e)),
        Stmt::SetBlock(node) => node.filter.iter().for_each(visit),
        Stmt::AutoEscape(node) => visit(&node.enabled),
        Stmt::FilterBlock(node) => visit(&node.filter),
        Stmt::Macro(node) => node.defaults.iter().for_each(visit),
        Stmt::CallBlock(node) => {
            for_each_call_expr(&node.call, visit);
            node.macro_decl.defaults.iter().for_each(visit);
        }
        Stmt::Set(node) => visit(&node.expr),
        Stmt::EmitExpr(node) => visit(&node.expr),
        Stmt::Import(node) => visit(&node.expr),
        Stmt::FromImport(node) => visit(&node.expr),
        Stmt::Include(node) => visit(&node.name),
        Stmt::Extends(node) => visit(&node.name),
        _ => {}
    }
}

fn for_each_stmt_body<'a>(stmt: &ast::Stmt<'a>, visit: &mut impl FnMut(&[ast::Stmt<'a>])) {
    use ast::Stmt;
    match stmt {
        Stmt::Template(node) => visit(&node.children),
        Stmt::ForLoop(node) => {
            visit(&node.body);
            visit(&node.else_body);
        }
        Stmt::IfCond(node) => {
            visit(&node.true_body);
            visit(&node.false_body);
        }
        Stmt::WithBlock(node) => visit(&node.body),
        Stmt::SetBlock(node) => visit(&node.body),
        Stmt::AutoEscape(node) => visit(&node.body),
        Stmt::FilterBlock(node) => visit(&node.body),
        Stmt::Block(node) => visit(&node.body),
        Stmt::Macro(node) => visit(&node.body),
        Stmt::CallBlock(node) => visit(&node.macro_decl.body),
        _ => {}
    }
}

fn for_each_expr_child<'a>(expr: &ast::Expr<'a>, visit: &mut impl FnMut(&ast::Expr<'a>)) {
    use ast::Expr;
    match expr {
        Expr::Filter(node) => {
            node.expr.iter().for_each(&mut *visit);
            for_each_call_arg_expr(&node.args, visit);
        }
        Expr::Slice(node) => {
            visit(&node.expr);
            node.start
                .iter()
                .chain(&node.stop)
                .chain(&node.step)
                .for_each(visit);
        }
        Expr::UnaryOp(node) => visit(&node.expr),
        Expr::BinOp(node) => {
            visit(&node.left);
            visit(&node.right);
        }
        Expr::Compare(node) => {
            visit(&node.expr);
            node.ops.iter().for_each(|op| visit(&op.expr));
        }
        Expr::IfExpr(node) => {
            visit(&node.test_expr);
            visit(&node.true_expr);
            node.false_expr.iter().for_each(visit);
        }
        Expr::Test(node) => {
            visit(&node.expr);
            for_each_call_arg_expr(&node.args, visit);
        }
        Expr::GetAttr(node) => visit(&node.expr),
        Expr::GetItem(node) => {
            visit(&node.expr);
            visit(&node.subscript_expr);
        }
        Expr::Call(node) => for_each_call_expr(node, visit),
        Expr::List(node) => node.items.iter().for_each(visit),
        Expr::Map(node) => node.keys.iter().chain(&node.values).for_each(visit),
        Expr::Var(_) | Expr::Const(_) => {}
    }
}

fn for_each_call_expr<'a>(call: &ast::Call<'a>, visit: &mut impl FnMut(&ast::Expr<'a>)) {
    visit(&call.expr);
    for_each_call_arg_expr(&call.args, visit);
}

fn for_each_call_arg_expr<'a>(args: &[ast::CallArg<'a>], visit: &mut impl FnMut(&ast::Expr<'a>)) {
    use ast::CallArg;
    for arg in args {
        match arg {
            CallArg::Pos(expr)
            | CallArg::Kwarg(_, expr)
            | CallArg::PosSplat(expr)
            | CallArg::KwargSplat(expr) => visit(expr),
        }
    }
}

fn walk_expr<'a>(expr: &ast::Expr<'a>, visit: &mut impl FnMut(&ast::Expr<'a>)) {
    visit(expr);
    for_each_expr_child(expr, &mut |child| walk_expr(child, visit));
}

fn walk_stmt<'a>(stmt: &ast::Stmt<'a>, visit: &mut impl FnMut(&ast::Stmt<'a>)) {
    visit(stmt);
    for_each_stmt_body(stmt, &mut |body| {
        body.iter().for_each(|child| walk_stmt(child, visit));
    });
}

/// Mirrors `template_detection.py::_get_guarded_toggle_default`: infer a
/// top-level `{% if param is not defined %}` / `{% if not param is defined %}`
/// / `{% if param is undefined %}` boolean assignment when `param` has exactly
/// one store binding in the template AST.
fn record_guarded_defaults(
    tree: &ast::Stmt<'_>,
    writes: [usize; 2],
    toggles: &mut [ToggleDefaults; 2],
) {
    if !writes.contains(&1) {
        return;
    }
    let ast::Stmt::Template(template) = tree else {
        return;
    };
    for guard in &template.children {
        let ast::Stmt::IfCond(guard) = guard else {
            continue;
        };
        if !guard.false_body.is_empty() {
            continue;
        }
        let (negated, test_expr) = match &guard.expr {
            ast::Expr::UnaryOp(op) if matches!(op.op, ast::UnaryOpKind::Not) => (true, &op.expr),
            expr => (false, expr),
        };
        let ast::Expr::Test(test) = test_expr else {
            continue;
        };
        let ast::Expr::Var(var) = &test.expr else {
            continue;
        };
        let Some(idx) = toggle_index(var.id) else {
            continue;
        };
        if writes[idx] != 1
            || !((test.name == "defined" && negated) || (test.name == "undefined" && !negated))
        {
            continue;
        }
        for statement in &guard.true_body {
            if let ast::Stmt::Set(set) = statement
                && matches!(&set.target, ast::Expr::Var(target) if target.id == var.id)
                && let ast::Expr::Const(value) = &set.expr
                && value.value.kind() == ValueKind::Bool
            {
                toggles[idx].guarded = Some(value.value.is_true());
                break;
            }
        }
    }
}

fn count_store_writes(stmt: &ast::Stmt<'_>, counts: &mut [usize; 2]) {
    match stmt {
        ast::Stmt::Set(node) => count_target_writes(&node.target, counts),
        ast::Stmt::SetBlock(node) => count_target_writes(&node.target, counts),
        ast::Stmt::ForLoop(node) => count_target_writes(&node.target, counts),
        ast::Stmt::WithBlock(node) => {
            for (target, _) in &node.assignments {
                count_target_writes(target, counts);
            }
        }
        _ => {}
    }
}

fn count_target_writes(target: &ast::Expr<'_>, counts: &mut [usize; 2]) {
    match target {
        ast::Expr::Var(var) => {
            if let Some(idx) = toggle_index(var.id) {
                counts[idx] += 1;
            }
        }
        ast::Expr::List(list) => list
            .items
            .iter()
            .for_each(|item| count_target_writes(item, counts)),
        _ => {}
    }
}

/// Mirrors `template_detection.py::_hunyuan_supports_low_effort`:
/// returns `false` when the template AST contains a `reasoning_effort not in [...]`
/// check over a literal list containing `"high"` and `"no_think"` without `"low"`,
/// and `true` otherwise (including malformed or unparseable templates).
pub(super) fn hunyuan_supports_low_effort(source: &str) -> bool {
    let Some(PreprocessedJinja::Source(source)) = preprocess_hf_jinja(source, true) else {
        return true;
    };
    let Ok(tree) = parse(
        &source,
        "chat_template",
        Default::default(),
        Default::default(),
    ) else {
        return true;
    };
    let mut result = None;
    walk_stmt(&tree, &mut |stmt| {
        if result.is_some() {
            return;
        }
        for_each_stmt_expr(stmt, &mut |expr| {
            walk_expr(expr, &mut |node| {
                if result.is_some() {
                    return;
                }
                // MiniJinja desugars single-op `x not in [...]` into
                // `UnaryOp(Not, BinOp(In, x, [...]))`; check that `not in`
                // sits directly between `var` and `list` so `not x in [...]`
                // (`Not(Compare(In))` in Python Jinja2) does not match.
                let ast::Expr::UnaryOp(unary) = node else {
                    return;
                };
                if !matches!(unary.op, ast::UnaryOpKind::Not) {
                    return;
                }
                let ast::Expr::BinOp(bin) = &unary.expr else {
                    return;
                };
                if !matches!(bin.op, ast::BinOpKind::In) {
                    return;
                }
                let ast::Expr::Var(var) = &bin.left else {
                    return;
                };
                let ast::Expr::List(list) = &bin.right else {
                    return;
                };
                if var.id != "reasoning_effort"
                    // MiniJinja parses both `[...]` lists and `(...)` tuples as `Expr::List`;
                    // Python's `_hunyuan_supports_low_effort` matches `jinja2.nodes.List` only.
                    || source.as_bytes().get(list.span().start_offset as usize) != Some(&b'[')
                    || !list
                        .items
                        .iter()
                        .all(|item| matches!(item, ast::Expr::Const(_)))
                {
                    return;
                }
                let Some(between) =
                    source.get(var.span().end_offset as usize..list.span().start_offset as usize)
                else {
                    return;
                };
                // Allow grouping parentheses around either operand (e.g.
                // `(reasoning_effort) not in (['no_think', 'high'])`), while still
                // rejecting `not reasoning_effort in [...]` and `not (reasoning_effort in [...])`.
                let mut op_tokens =
                    tokenize(between, true, Default::default(), Default::default()).peekable();
                while matches!(op_tokens.peek(), Some(Ok((Token::ParenClose, _)))) {
                    op_tokens.next();
                }
                let mut is_not_in = matches!(op_tokens.next(), Some(Ok((Token::Ident("not"), _))))
                    && matches!(op_tokens.next(), Some(Ok((Token::Ident("in"), _))));
                while is_not_in && matches!(op_tokens.peek(), Some(Ok((Token::ParenOpen, _)))) {
                    op_tokens.next();
                }
                is_not_in = is_not_in && op_tokens.next().is_none();
                if !is_not_in {
                    return;
                }
                let has = |needle: &str| {
                    list.items.iter().any(|item| {
                        matches!(item, ast::Expr::Const(c) if c.value.as_str() == Some(needle))
                    })
                };
                if has("high") && has("no_think") {
                    result = Some(has("low"));
                }
            });
        });
    });
    result.unwrap_or(true)
}
