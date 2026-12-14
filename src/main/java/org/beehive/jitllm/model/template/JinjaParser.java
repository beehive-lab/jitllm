/*
 * Copyright (c) 2024-2026, APT Group, Department of Computer Science,
 * The University of Manchester.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 */
package org.beehive.jitllm.model.template;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.beehive.jitllm.model.template.JinjaLexer.Kind;
import org.beehive.jitllm.model.template.JinjaLexer.Segment;
import org.beehive.jitllm.model.template.JinjaLexer.TagKind;
import org.beehive.jitllm.model.template.JinjaLexer.Token;

/** Builds the statement and expression tree of a template, with Jinja's operator precedence. */
final class JinjaParser {

    // ---- statements ----

    sealed interface Node {}

    record Text(String text) implements Node {}

    record Output(Expr expr, int line) implements Node {}

    record Branch(Expr condition, List<Node> body) {}

    record If(List<Branch> branches, List<Node> otherwise) implements Node {}

    record For(
            List<String> targets,
            Expr iterable,
            Expr filter,
            List<Node> body,
            List<Node> otherwise,
            int line)
            implements Node {}

    /** {@code set name = value} or {@code set ns.attr = value}; {@code attr} null for the first. */
    record Assign(List<String> names, String attr, Expr value, int line) implements Node {}

    record Macro(String name, List<String> params, List<Expr> defaults, List<Node> body)
            implements Node {}

    // ---- expressions ----

    sealed interface Expr {}

    record Literal(Object value) implements Expr {}

    record ListLiteral(List<Expr> items) implements Expr {}

    record DictLiteral(List<Expr> keys, List<Expr> values) implements Expr {}

    record Name(String name) implements Expr {}

    record Attr(Expr target, String name) implements Expr {}

    record Item(Expr target, Expr key) implements Expr {}

    record Slice(Expr target, Expr start, Expr stop, Expr step) implements Expr {}

    record Call(Expr callee, List<Expr> args, Map<String, Expr> kwargs, int line) implements Expr {}

    record Filter(Expr target, String name, List<Expr> args, Map<String, Expr> kwargs, int line)
            implements Expr {}

    record TestExpr(Expr target, String name, boolean negated, List<Expr> args, int line)
            implements Expr {}

    record Unary(String op, Expr operand) implements Expr {}

    record Binary(String op, Expr left, Expr right, int line) implements Expr {}

    record Conditional(Expr then, Expr condition, Expr otherwise) implements Expr {}

    // ---- parser state ----

    private final List<Segment> segments;
    private int seg;

    private List<Token> tokens;
    private int pos;
    private int line;

    JinjaParser(String source) {
        this.segments = JinjaLexer.segments(source);
    }

    List<Node> parse() {
        List<Node> body = statements(Set.of());
        if (seg < segments.size()) {
            throw error("unexpected '" + firstWord(segments.get(seg).inside()) + "'");
        }
        return body;
    }

    /** Parses until a block tag whose first word is in {@code stop}; leaves it unconsumed. */
    private List<Node> statements(java.util.Set<String> stop) {
        List<Node> out = new ArrayList<>();
        while (seg < segments.size()) {
            Segment s = segments.get(seg);
            line = s.line();
            if (s.isText()) {
                out.add(new Text(s.text()));
                seg++;
                continue;
            }
            if (s.kind() == TagKind.OUTPUT) {
                begin(s);
                Expr e = expression();
                expectEnd();
                out.add(new Output(e, s.line()));
                seg++;
                continue;
            }
            String word = firstWord(s.inside());
            if (stop.contains(word)) {
                return out;
            }
            begin(s);
            out.add(statement(word));
        }
        if (!stop.isEmpty()) {
            throw error("missing " + String.join(" or ", stop));
        }
        return out;
    }

    private Node statement(String word) {
        pos++; // the keyword
        switch (word) {
            case "if" -> {
                List<Branch> branches = new ArrayList<>();
                Expr condition = expression();
                expectEnd();
                seg++;
                List<Node> body = statements(Set.of("elif", "else", "endif"));
                branches.add(new Branch(condition, body));
                List<Node> otherwise = List.of();
                while (true) {
                    String w = currentWord();
                    begin(segments.get(seg));
                    pos++;
                    if (w.equals("elif")) {
                        Expr c = expression();
                        expectEnd();
                        seg++;
                        branches.add(new Branch(c, statements(Set.of("elif", "else", "endif"))));
                    } else if (w.equals("else")) {
                        expectEnd();
                        seg++;
                        otherwise = statements(Set.of("endif"));
                    } else {
                        expectEnd();
                        seg++;
                        return new If(branches, otherwise);
                    }
                }
            }
            case "for" -> {
                int forLine = line;
                List<String> targets = new ArrayList<>();
                targets.add(name());
                while (peek().is(",")) {
                    pos++;
                    targets.add(name());
                }
                expectWord("in");
                Expr iterable = orExpression(); // a conditional here would swallow the filter
                Expr filter = null;
                if (peek().is("if")) {
                    pos++;
                    filter = expression();
                }
                if (peek().is("recursive")) {
                    throw error("recursive loops are not supported");
                }
                expectEnd();
                seg++;
                List<Node> body = statements(Set.of("else", "endfor"));
                List<Node> otherwise = List.of();
                if (currentWord().equals("else")) {
                    begin(segments.get(seg));
                    pos++;
                    expectEnd();
                    seg++;
                    otherwise = statements(Set.of("endfor"));
                }
                closeBlock("endfor");
                return new For(targets, iterable, filter, body, otherwise, forLine);
            }
            case "set" -> {
                int setLine = line;
                List<String> names = new ArrayList<>();
                names.add(name());
                String attr = null;
                if (peek().is(".")) {
                    pos++;
                    attr = name();
                }
                while (peek().is(",")) {
                    pos++;
                    names.add(name());
                }
                if (!peek().is("=")) {
                    throw error("block assignments ({% set x %}...{% endset %}) are not supported");
                }
                pos++;
                Expr value = expression();
                if (peek().is(",")) {
                    List<Expr> items = new ArrayList<>(List.of(value));
                    while (peek().is(",")) {
                        pos++;
                        items.add(expression());
                    }
                    value = new ListLiteral(items);
                }
                expectEnd();
                seg++;
                return new Assign(names, attr, value, setLine);
            }
            case "macro" -> {
                String macroName = name();
                expectOp("(");
                List<String> params = new ArrayList<>();
                List<Expr> defaults = new ArrayList<>();
                while (!peek().is(")")) {
                    params.add(name());
                    if (peek().is("=")) {
                        pos++;
                        defaults.add(expression());
                    } else {
                        defaults.add(null);
                    }
                    if (peek().is(",")) {
                        pos++;
                    }
                }
                expectOp(")");
                expectEnd();
                seg++;
                List<Node> body = statements(Set.of("endmacro"));
                closeBlock("endmacro");
                return new Macro(macroName, params, defaults, body);
            }
            case "generation" -> {
                // transformers' training-mask marker: renders its body unchanged.
                expectEnd();
                seg++;
                List<Node> body = statements(Set.of("endgeneration"));
                closeBlock("endgeneration");
                return new If(List.of(new Branch(new Literal(Boolean.TRUE), body)), List.of());
            }
            default -> throw error("unsupported tag '" + word + "'");
        }
    }

    private void closeBlock(String word) {
        begin(segments.get(seg));
        pos++;
        expectEnd();
        seg++;
    }

    private String currentWord() {
        if (seg >= segments.size()) {
            throw error("unexpected end of template");
        }
        return firstWord(segments.get(seg).inside());
    }

    private static String firstWord(String inside) {
        String t = inside.strip();
        int k = 0;
        while (k < t.length() && (Character.isLetterOrDigit(t.charAt(k)) || t.charAt(k) == '_')) {
            k++;
        }
        return t.substring(0, k);
    }

    private void begin(Segment s) {
        tokens = JinjaLexer.tokens(s.inside(), s.line());
        pos = 0;
        line = s.line();
    }

    // ---- expressions, lowest precedence first ----

    Expr expression() {
        Expr e = orExpression();
        if (peek().is("if")) {
            pos++;
            Expr condition = orExpression();
            Expr otherwise = null;
            if (peek().is("else")) {
                pos++;
                otherwise = expression();
            }
            return new Conditional(e, condition, otherwise);
        }
        return e;
    }

    private Expr orExpression() {
        Expr left = andExpression();
        while (peek().is("or")) {
            pos++;
            left = new Binary("or", left, andExpression(), line);
        }
        return left;
    }

    private Expr andExpression() {
        Expr left = notExpression();
        while (peek().is("and")) {
            pos++;
            left = new Binary("and", left, notExpression(), line);
        }
        return left;
    }

    private Expr notExpression() {
        if (peek().is("not")) {
            pos++;
            return new Unary("not", notExpression());
        }
        return comparison();
    }

    private Expr comparison() {
        Expr left = math1();
        while (true) {
            Token t = peek();
            String op = null;
            if (t.kind() == Kind.OP
                    && (t.text().equals("==")
                            || t.text().equals("!=")
                            || t.text().equals("<")
                            || t.text().equals(">")
                            || t.text().equals("<=")
                            || t.text().equals(">="))) {
                op = t.text();
                pos++;
            } else if (t.is("in")) {
                op = "in";
                pos++;
            } else if (t.is("not") && tokens.get(pos + 1).is("in")) {
                op = "not in";
                pos += 2;
            }
            if (op == null) {
                return left;
            }
            left = new Binary(op, left, math1(), line);
        }
    }

    private Expr math1() {
        Expr left = concat();
        while (peek().is("+") || peek().is("-")) {
            String op = tokens.get(pos++).text();
            left = new Binary(op, left, concat(), line);
        }
        return left;
    }

    private Expr concat() {
        Expr left = math2();
        while (peek().is("~")) {
            pos++;
            left = new Binary("~", left, math2(), line);
        }
        return left;
    }

    private Expr math2() {
        Expr left = power();
        while (peek().is("*") || peek().is("/") || peek().is("//") || peek().is("%")) {
            String op = tokens.get(pos++).text();
            left = new Binary(op, left, power(), line);
        }
        return left;
    }

    private Expr power() {
        Expr left = unary(true);
        while (peek().is("**")) {
            pos++;
            left = new Binary("**", left, unary(true), line);
        }
        return left;
    }

    private Expr unary(boolean withFilter) {
        Expr e;
        if (peek().is("-")) {
            pos++;
            e = new Unary("-", unary(false));
        } else if (peek().is("+")) {
            pos++;
            e = unary(false);
        } else {
            e = postfix(primary());
        }
        return withFilter ? filters(e) : e;
    }

    private Expr primary() {
        Token t = tokens.get(pos++);
        switch (t.kind()) {
            case STRING -> {
                StringBuilder sb = new StringBuilder((String) t.value());
                while (peek().kind() == Kind.STRING) { // adjacent literals concatenate
                    sb.append((String) tokens.get(pos++).value());
                }
                return new Literal(sb.toString());
            }
            case INT, FLOAT -> {
                return new Literal(t.value());
            }
            case NAME -> {
                return switch (t.text()) {
                    case "true", "True" -> new Literal(Boolean.TRUE);
                    case "false", "False" -> new Literal(Boolean.FALSE);
                    case "none", "None" -> new Literal(null);
                    default -> new Name(t.text());
                };
            }
            case OP -> {
                if (t.text().equals("(")) {
                    if (peek().is(")")) {
                        pos++;
                        return new ListLiteral(List.of());
                    }
                    Expr e = expression();
                    if (peek().is(",")) {
                        List<Expr> items = new ArrayList<>(List.of(e));
                        while (peek().is(",")) {
                            pos++;
                            if (peek().is(")")) {
                                break;
                            }
                            items.add(expression());
                        }
                        expectOp(")");
                        return new ListLiteral(items);
                    }
                    expectOp(")");
                    return e;
                }
                if (t.text().equals("[")) {
                    List<Expr> items = new ArrayList<>();
                    while (!peek().is("]")) {
                        items.add(expression());
                        if (!peek().is("]")) {
                            expectOp(",");
                        }
                    }
                    pos++;
                    return new ListLiteral(items);
                }
                if (t.text().equals("{")) {
                    List<Expr> keys = new ArrayList<>();
                    List<Expr> values = new ArrayList<>();
                    while (!peek().is("}")) {
                        keys.add(expression());
                        expectOp(":");
                        values.add(expression());
                        if (!peek().is("}")) {
                            expectOp(",");
                        }
                    }
                    pos++;
                    return new DictLiteral(keys, values);
                }
            }
            default -> {}
        }
        throw error("unexpected '" + t.text() + "'");
    }

    private Expr postfix(Expr e) {
        while (true) {
            if (peek().is(".")) {
                pos++;
                Token t = tokens.get(pos++);
                if (t.kind() == Kind.INT) {
                    e = new Item(e, new Literal(t.value()));
                } else if (t.kind() == Kind.NAME) {
                    e = new Attr(e, t.text());
                } else {
                    throw error("expected an attribute name");
                }
            } else if (peek().is("[")) {
                pos++;
                e = subscript(e);
            } else if (peek().is("(")) {
                e = call(e);
            } else {
                return e;
            }
        }
    }

    private Expr subscript(Expr target) {
        Expr start = null;
        if (!peek().is(":")) {
            start = expression();
            if (peek().is("]")) {
                pos++;
                return new Item(target, start);
            }
        }
        expectOp(":");
        Expr stop = null;
        Expr step = null;
        if (!peek().is("]") && !peek().is(":")) {
            stop = expression();
        }
        if (peek().is(":")) {
            pos++;
            if (!peek().is("]")) {
                step = expression();
            }
        }
        expectOp("]");
        return new Slice(target, start, stop, step);
    }

    private Call call(Expr callee) {
        int callLine = line;
        expectOp("(");
        List<Expr> args = new ArrayList<>();
        Map<String, Expr> kwargs = new LinkedHashMap<>();
        while (!peek().is(")")) {
            if (peek().kind() == Kind.NAME && tokens.get(pos + 1).is("=")) {
                String key = tokens.get(pos).text();
                pos += 2;
                kwargs.put(key, expression());
            } else {
                args.add(expression());
            }
            if (!peek().is(")")) {
                expectOp(",");
            }
        }
        pos++;
        return new Call(callee, args, kwargs, callLine);
    }

    private Expr filters(Expr e) {
        while (true) {
            if (peek().is("|")) {
                pos++;
                String filterName = name();
                List<Expr> args = List.of();
                Map<String, Expr> kwargs = Map.of();
                if (peek().is("(")) {
                    Call c = call(new Name(filterName));
                    args = c.args();
                    kwargs = c.kwargs();
                }
                e = new Filter(e, filterName, args, kwargs, line);
            } else if (peek().is("is")) {
                pos++;
                boolean negated = false;
                if (peek().is("not")) {
                    pos++;
                    negated = true;
                }
                String testName = name();
                List<Expr> args = List.of();
                if (peek().is("(")) {
                    args = call(new Name(testName)).args();
                } else if (startsArgument(peek())) {
                    args = List.of(unary(false));
                }
                e = new TestExpr(e, testName, negated, args, line);
            } else {
                return e;
            }
        }
    }

    /** {@code x is sameas y}: a test may take one bare argument. */
    private static boolean startsArgument(Token t) {
        return switch (t.kind()) {
            case STRING, INT, FLOAT -> true;
            case NAME -> !Set.of("and", "or", "if", "else", "not", "in", "is").contains(t.text());
            default -> false;
        };
    }

    // ---- token helpers ----

    private Token peek() {
        return tokens.get(Math.min(pos, tokens.size() - 1));
    }

    private String name() {
        Token t = tokens.get(pos++);
        if (t.kind() != Kind.NAME) {
            throw error("expected a name, got '" + t.text() + "'");
        }
        return t.text();
    }

    private void expectWord(String word) {
        if (!peek().is(word)) {
            throw error("expected '" + word + "'");
        }
        pos++;
    }

    private void expectOp(String op) {
        if (!peek().is(op)) {
            throw error("expected '" + op + "', got '" + peek().text() + "'");
        }
        pos++;
    }

    private void expectEnd() {
        if (peek().kind() != Kind.END) {
            throw error("unexpected '" + peek().text() + "'");
        }
    }

    private TemplateException error(String message) {
        return new TemplateException("template line " + line + ": " + message, line);
    }
}
