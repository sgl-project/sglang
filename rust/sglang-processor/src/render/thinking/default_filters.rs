//! The literal defaults on request variables, as in
//! `template_detection.py::_has_toggle_default_assignment`.

use std::borrow::Cow;
use std::collections::HashSet;

use minijinja::machinery::{Token, ast, parse, tokenize};
use minijinja::value::ValueKind;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScopeTag {
    Generation,
    With,
}

/// Rewrite HF `{% generation %}` blocks to `{% with %}` and elide Jinja2
/// `loopcontrols` (`{% break %}` / `{% continue %}`) for MiniJinja AST parsing.
/// Returns `None` on `{% do %}` (omitted in `template_detection.py`), malformed
/// rewritten tags, or mismatched/unclosed `generation`/`with` blocks.
fn preprocess_hf_jinja(source: &str) -> Option<Cow<'_, str>> {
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
            "do" => return None,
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
    if copied_until == 0 {
        return Some(Cow::Borrowed(source));
    }
    rewritten.push_str(source.get(copied_until..)?);
    Some(Cow::Owned(rewritten))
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

/// Summary of top-level variables read before any binding in scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::render) struct UndeclaredVarsSummary {
    pub(in crate::render) reads_response_format: bool,
    pub(in crate::render) all_in_allowlist: bool,
}

fn parse_preprocessed_ast<R>(source: &str, visit: impl FnOnce(&ast::Stmt<'_>) -> R) -> Option<R> {
    let source = preprocess_hf_jinja(source)?;
    let tree = parse(
        &source,
        "chat_template",
        Default::default(),
        Default::default(),
    )
    .ok()?;
    Some(visit(&tree))
}

impl DefaultFilters {
    pub(super) fn parse(source: &str) -> Option<Self> {
        parse_preprocessed_ast(source, |tree| {
            let mut defaults = Self::default();
            let mut writes = [0usize; 2];
            walk_stmt(tree, &mut |stmt| {
                count_store_writes(stmt, &mut writes);
                for_each_stmt_expr(stmt, &mut |expr| {
                    walk_expr(expr, &mut |node| {
                        if let ast::Expr::Filter(filter) = node {
                            defaults.record(filter);
                        }
                    });
                });
            });
            record_guarded_defaults(tree, writes, &mut defaults.toggles);
            defaults
        })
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

/// Inspect every top-level variable read before any binding in scope, returning
/// `None` on templates that cannot be analyzed cleanly (e.g. `{% do %}`,
/// `{% include %}`, or non-empty `{% with %}` where MiniJinja's sequential
/// scoping differs from Python Jinja2's simultaneous assignment evaluation).
pub(in crate::render) fn summarize_undeclared(
    source: &str,
    allowed: &[&str],
) -> Option<UndeclaredVarsSummary> {
    parse_preprocessed_ast(source, |tree| {
        let mut bound = vec!["self"];
        let mut out = HashSet::new();
        collect_undeclared(tree, &mut bound, &mut out)?;
        Some(UndeclaredVarsSummary {
            reads_response_format: out.contains("response_format"),
            all_in_allowlist: out.iter().all(|name| allowed.contains(name)),
        })
    })
    .flatten()
}

fn push_bound<'a>(bound: &mut Vec<&'a str>, name: &'a str) {
    if !bound.contains(&name) {
        bound.push(name);
    }
}

fn bind_target<'a>(target: &ast::Expr<'a>, bound: &mut Vec<&'a str>, out: &mut HashSet<&'a str>) {
    match target {
        ast::Expr::Var(var) => push_bound(bound, var.id),
        ast::Expr::List(list) => list.items.iter().for_each(|i| bind_target(i, bound, out)),
        ast::Expr::GetAttr(attr) => record_expr(&attr.expr, bound, out),
        _ => {}
    }
}

fn record_expr<'a>(expr: &ast::Expr<'a>, bound: &[&'a str], out: &mut HashSet<&'a str>) {
    walk_expr(expr, &mut |node| {
        if let ast::Expr::Var(var) = node
            && !bound.contains(&var.id)
        {
            out.insert(var.id);
        }
    });
}

fn walk_scoped<'a>(
    stmts: &[ast::Stmt<'a>],
    bound: &mut Vec<&'a str>,
    out: &mut HashSet<&'a str>,
) -> Option<()> {
    let base = bound.len();
    for stmt in stmts {
        collect_undeclared(stmt, bound, out)?;
    }
    bound.truncate(base);
    Some(())
}

fn walk_macro<'a>(
    m: &ast::Macro<'a>,
    bound: &mut Vec<&'a str>,
    out: &mut HashSet<&'a str>,
) -> Option<()> {
    let base = bound.len();
    for name in ["caller", "varargs", "kwargs"] {
        push_bound(bound, name);
    }
    m.args.iter().for_each(|a| bind_target(a, bound, out));
    let ok = m
        .body
        .iter()
        .try_for_each(|child| collect_undeclared(child, bound, out));
    bound.truncate(base);
    ok
}

fn collect_undeclared<'a>(
    stmt: &ast::Stmt<'a>,
    bound: &mut Vec<&'a str>,
    out: &mut HashSet<&'a str>,
) -> Option<()> {
    use ast::Stmt;
    match stmt {
        Stmt::Template(node) => {
            for child in &node.children {
                collect_undeclared(child, bound, out)?;
            }
        }
        Stmt::EmitExpr(node) => record_expr(&node.expr, bound, out),
        Stmt::EmitRaw(_) | Stmt::Continue(_) | Stmt::Break(_) => {}
        Stmt::ForLoop(node) => {
            record_expr(&node.iter, bound, out);
            let base = bound.len();
            bind_target(&node.target, bound, out);
            node.filter_expr
                .iter()
                .for_each(|f| record_expr(f, bound, out));
            push_bound(bound, "loop");
            let ok = node
                .body
                .iter()
                .try_for_each(|child| collect_undeclared(child, bound, out));
            bound.truncate(base);
            ok?;
            walk_scoped(&node.else_body, bound, out)?;
        }
        Stmt::IfCond(node) => {
            record_expr(&node.expr, bound, out);
            if node.false_body.is_empty() {
                return walk_scoped(&node.true_body, bound, out);
            }
            let base = bound.len();
            for child in &node.true_body {
                collect_undeclared(child, bound, out)?;
            }
            let true_added: Vec<&'a str> = bound.drain(base..).collect();
            for child in &node.false_body {
                collect_undeclared(child, bound, out)?;
            }
            let false_added: Vec<&'a str> = bound.drain(base..).collect();
            for name in true_added {
                if false_added.contains(&name) {
                    push_bound(bound, name);
                }
            }
        }
        Stmt::WithBlock(node) => {
            if !node.assignments.is_empty() {
                return None;
            }
            walk_scoped(&node.body, bound, out)?;
        }
        Stmt::Set(node) => {
            record_expr(&node.expr, bound, out);
            bind_target(&node.target, bound, out);
        }
        Stmt::SetBlock(node) => {
            node.filter.iter().for_each(|e| record_expr(e, bound, out));
            walk_scoped(&node.body, bound, out)?;
            bind_target(&node.target, bound, out);
        }
        Stmt::AutoEscape(node) => {
            record_expr(&node.enabled, bound, out);
            walk_scoped(&node.body, bound, out)?;
        }
        Stmt::FilterBlock(node) => {
            record_expr(&node.filter, bound, out);
            walk_scoped(&node.body, bound, out)?;
        }
        Stmt::Block(node) => {
            let base = bound.len();
            push_bound(bound, "super");
            let ok = node
                .body
                .iter()
                .try_for_each(|child| collect_undeclared(child, bound, out));
            bound.truncate(base);
            ok?;
        }
        Stmt::Macro(m) => {
            m.defaults.iter().for_each(|e| record_expr(e, bound, out));
            push_bound(bound, m.name);
            walk_macro(m, bound, out)?;
        }
        Stmt::CallBlock(node) => {
            for_each_call_expr(&node.call, &mut |e| record_expr(e, bound, out));
            node.macro_decl
                .defaults
                .iter()
                .for_each(|e| record_expr(e, bound, out));
            walk_macro(&node.macro_decl, bound, out)?;
        }
        Stmt::Import(_)
        | Stmt::FromImport(_)
        | Stmt::Include(_)
        | Stmt::Extends(_)
        | Stmt::Do(_) => return None,
    }
    Some(())
}
