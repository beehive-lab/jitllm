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

import static org.beehive.jitllm.model.template.PyValues.UNDEFINED;
import static org.beehive.jitllm.model.template.PyValues.repr;
import static org.beehive.jitllm.model.template.PyValues.str;
import static org.beehive.jitllm.model.template.PyValues.truthy;

import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import org.beehive.jitllm.model.template.JinjaParser.Assign;
import org.beehive.jitllm.model.template.JinjaParser.Attr;
import org.beehive.jitllm.model.template.JinjaParser.Binary;
import org.beehive.jitllm.model.template.JinjaParser.Branch;
import org.beehive.jitllm.model.template.JinjaParser.Call;
import org.beehive.jitllm.model.template.JinjaParser.Conditional;
import org.beehive.jitllm.model.template.JinjaParser.DictLiteral;
import org.beehive.jitllm.model.template.JinjaParser.Expr;
import org.beehive.jitllm.model.template.JinjaParser.Filter;
import org.beehive.jitllm.model.template.JinjaParser.For;
import org.beehive.jitllm.model.template.JinjaParser.If;
import org.beehive.jitllm.model.template.JinjaParser.Item;
import org.beehive.jitllm.model.template.JinjaParser.ListLiteral;
import org.beehive.jitllm.model.template.JinjaParser.Literal;
import org.beehive.jitllm.model.template.JinjaParser.Macro;
import org.beehive.jitllm.model.template.JinjaParser.Name;
import org.beehive.jitllm.model.template.JinjaParser.Node;
import org.beehive.jitllm.model.template.JinjaParser.Output;
import org.beehive.jitllm.model.template.JinjaParser.Slice;
import org.beehive.jitllm.model.template.JinjaParser.TestExpr;
import org.beehive.jitllm.model.template.JinjaParser.Text;
import org.beehive.jitllm.model.template.JinjaParser.Unary;
import org.beehive.jitllm.model.template.PyValues.Namespace;

/**
 * A chat template, the Jinja source a GGUF file carries in {@code tokenizer.chat_template},
 * compiled once and rendered per conversation.
 *
 * <p>It renders the subset of Jinja that chat templates use, with the semantics they are written
 * against: Jinja2 on Python, {@code trim_blocks} and {@code lstrip_blocks} on, a sandbox (no
 * attribute other than dictionary keys and a fixed set of string, list and dictionary methods), and
 * {@code tojson} as {@code json.dumps(..., ensure_ascii=False)}. Globals: {@code raise_exception},
 * {@code namespace}, {@code range}, and {@code strftime_now} only when the context asks for it. A
 * construct outside the subset is refused when the template is compiled or rendered, with the line,
 * never rendered approximately.
 *
 * <p>Immutable and thread-safe once compiled; each {@link #render} has its own state.
 */
public final class ChatTemplate {

    private final List<Node> body;

    private ChatTemplate(List<Node> body) {
        this.body = body;
    }

    /**
     * @throws TemplateException for a syntax error or an unsupported construct
     */
    public static ChatTemplate compile(String source) {
        return new ChatTemplate(new JinjaParser(source).parse());
    }

    /**
     * Renders with {@code context} as the template's variables. Values are Java strings, numbers
     * ({@code Long}, {@code Double}), booleans, {@code null} (None), lists and string-keyed maps. A
     * key present with a {@code null} value is defined and None; an absent key is undefined.
     *
     * @throws TemplateException for an error the template raises or a value it cannot handle
     */
    public String render(Map<String, Object> context) {
        Scope root = new Scope(null);
        root.vars.putAll(context);
        StringBuilder out = new StringBuilder();
        new Run(root).nodes(body, root, out);
        return out.toString();
    }

    /** Converts JSON text into template values, integers as {@code Long}. */
    public static Object json(String text) {
        return PyValues.parseJson(text);
    }

    // ---- runtime ----

    private static final class Scope {
        final Scope parent;
        final Map<String, Object> vars = new HashMap<>();

        Scope(Scope parent) {
            this.parent = parent;
        }

        Object get(String name) {
            for (Scope s = this; s != null; s = s.parent) {
                if (s.vars.containsKey(name)) {
                    return s.vars.get(name);
                }
            }
            return UNDEFINED;
        }
    }

    @FunctionalInterface
    private interface Callable {
        Object call(List<Object> args, Map<String, Object> kwargs);
    }

    /** One render: holds the root scope macros are evaluated against. */
    private static final class Run {
        private final Scope root;

        Run(Scope root) {
            this.root = root;
        }

        void nodes(List<Node> nodes, Scope scope, StringBuilder out) {
            for (Node n : nodes) {
                node(n, scope, out);
            }
        }

        void node(Node n, Scope scope, StringBuilder out) {
            switch (n) {
                case Text t -> out.append(t.text());
                case Output o -> out.append(str(eval(o.expr(), scope)));
                case If i -> {
                    for (Branch b : i.branches()) {
                        if (truthy(eval(b.condition(), scope))) {
                            nodes(b.body(), scope, out);
                            return;
                        }
                    }
                    nodes(i.otherwise(), scope, out);
                }
                case For f -> loop(f, scope, out);
                case Assign a -> assign(a, scope);
                case Macro m -> scope.vars.put(m.name(), macro(m));
            }
        }

        private void assign(Assign a, Scope scope) {
            Object value = eval(a.value(), scope);
            if (a.attr() != null) {
                Object target = scope.get(a.names().get(0));
                if (!(target instanceof Namespace ns)) {
                    throw new TemplateException(
                            "template line "
                                    + a.line()
                                    + ": can only set attributes of a namespace",
                            a.line());
                }
                ns.values.put(a.attr(), value);
                return;
            }
            if (a.names().size() == 1) {
                scope.vars.put(a.names().get(0), value);
                return;
            }
            List<Object> items = iterate(value);
            if (items.size() != a.names().size()) {
                throw new TemplateException(
                        "template line " + a.line() + ": cannot unpack " + items.size() + " values",
                        a.line());
            }
            for (int i = 0; i < items.size(); i++) {
                scope.vars.put(a.names().get(i), items.get(i));
            }
        }

        private void loop(For f, Scope scope, StringBuilder out) {
            List<Object> items = new ArrayList<>();
            for (Object item : iterate(eval(f.iterable(), scope))) {
                if (f.filter() != null) {
                    Scope probe = new Scope(scope);
                    bind(f, probe, item);
                    if (!truthy(eval(f.filter(), probe))) {
                        continue;
                    }
                }
                items.add(item);
            }
            if (items.isEmpty()) {
                nodes(f.otherwise(), scope, out);
                return;
            }
            for (int i = 0; i < items.size(); i++) {
                Scope inner = new Scope(scope);
                bind(f, inner, items.get(i));
                Map<String, Object> info = new LinkedHashMap<>();
                info.put("index", (long) i + 1);
                info.put("index0", (long) i);
                info.put("revindex", (long) (items.size() - i));
                info.put("revindex0", (long) (items.size() - i - 1));
                info.put("first", i == 0);
                info.put("last", i == items.size() - 1);
                info.put("length", (long) items.size());
                info.put("previtem", i > 0 ? items.get(i - 1) : UNDEFINED);
                info.put("nextitem", i + 1 < items.size() ? items.get(i + 1) : UNDEFINED);
                inner.vars.put("loop", info);
                nodes(f.body(), inner, out);
            }
        }

        private void bind(For f, Scope scope, Object item) {
            if (f.targets().size() == 1) {
                scope.vars.put(f.targets().get(0), item);
                return;
            }
            List<Object> parts = iterate(item);
            if (parts.size() != f.targets().size()) {
                throw new TemplateException(
                        "template line " + f.line() + ": cannot unpack " + parts.size() + " values",
                        f.line());
            }
            for (int k = 0; k < parts.size(); k++) {
                scope.vars.put(f.targets().get(k), parts.get(k));
            }
        }

        private Callable macro(Macro m) {
            return (args, kwargs) -> {
                Scope scope = new Scope(root);
                for (int i = 0; i < m.params().size(); i++) {
                    String p = m.params().get(i);
                    Object v;
                    if (i < args.size()) {
                        v = args.get(i);
                    } else if (kwargs.containsKey(p)) {
                        v = kwargs.get(p);
                    } else if (m.defaults().get(i) != null) {
                        v = eval(m.defaults().get(i), scope);
                    } else {
                        v = UNDEFINED;
                    }
                    scope.vars.put(p, v);
                }
                StringBuilder out = new StringBuilder();
                nodes(m.body(), scope, out);
                return out.toString();
            };
        }

        // ---- expressions ----

        @SuppressWarnings("unchecked")
        Object eval(Expr e, Scope scope) {
            return switch (e) {
                case Literal l -> l.value();
                case Name n -> scope.get(n.name());
                case ListLiteral l -> {
                    List<Object> out = new ArrayList<>();
                    for (Expr x : l.items()) {
                        out.add(eval(x, scope));
                    }
                    yield out;
                }
                case DictLiteral d -> {
                    Map<String, Object> out = new LinkedHashMap<>();
                    for (int i = 0; i < d.keys().size(); i++) {
                        out.put(str(eval(d.keys().get(i), scope)), eval(d.values().get(i), scope));
                    }
                    yield out;
                }
                case Attr a -> attribute(eval(a.target(), scope), a.name());
                case Item i -> item(eval(i.target(), scope), eval(i.key(), scope));
                case Slice s ->
                        slice(
                                eval(s.target(), scope),
                                s.start() == null ? null : eval(s.start(), scope),
                                s.stop() == null ? null : eval(s.stop(), scope),
                                s.step() == null ? null : eval(s.step(), scope));
                case Call c -> call(c, scope);
                case Filter f -> filter(f, scope);
                case TestExpr t -> {
                    boolean r = test(t, eval(t.target(), scope), scope);
                    yield t.negated() != r;
                }
                case Unary u -> {
                    Object v = eval(u.operand(), scope);
                    if (u.op().equals("not")) {
                        yield !truthy(v);
                    }
                    if (v instanceof Long l) {
                        yield -l;
                    }
                    yield -PyValues.toDouble(v);
                }
                case Binary b -> binary(b, scope);
                case Conditional c ->
                        truthy(eval(c.condition(), scope))
                                ? eval(c.then(), scope)
                                : c.otherwise() == null ? UNDEFINED : eval(c.otherwise(), scope);
            };
        }

        private Object binary(Binary b, Scope scope) {
            switch (b.op()) {
                case "and" -> {
                    Object l = eval(b.left(), scope);
                    return truthy(l) ? eval(b.right(), scope) : l;
                }
                case "or" -> {
                    Object l = eval(b.left(), scope);
                    return truthy(l) ? l : eval(b.right(), scope);
                }
                default -> {}
            }
            Object l = eval(b.left(), scope);
            Object r = eval(b.right(), scope);
            try {
                return switch (b.op()) {
                    case "==" -> PyValues.equal(l, r);
                    case "!=" -> !PyValues.equal(l, r);
                    case "<" -> PyValues.compare(l, r) < 0;
                    case ">" -> PyValues.compare(l, r) > 0;
                    case "<=" -> PyValues.compare(l, r) <= 0;
                    case ">=" -> PyValues.compare(l, r) >= 0;
                    case "in" -> contains(r, l);
                    case "not in" -> !contains(r, l);
                    case "~" -> str(l) + str(r);
                    case "+" -> add(l, r);
                    case "-", "*", "/", "//", "%", "**" -> arithmetic(b.op(), l, r);
                    default -> throw new TemplateException("unknown operator " + b.op(), b.line());
                };
            } catch (TemplateException failure) {
                throw failure.line() == 0
                        ? new TemplateException(
                                "template line " + b.line() + ": " + failure.getMessage(), b.line())
                        : failure;
            }
        }

        @SuppressWarnings("unchecked")
        private static Object add(Object l, Object r) {
            if (l instanceof String a && r instanceof String c) {
                return a + c;
            }
            if (l instanceof List<?> a && r instanceof List<?> c) {
                List<Object> out = new ArrayList<>(a);
                out.addAll(c);
                return out;
            }
            if (PyValues.isNumber(l) && PyValues.isNumber(r)) {
                return arithmetic("+", l, r);
            }
            throw new TemplateException("cannot add " + repr(l) + " and " + repr(r), 0);
        }

        private static Object arithmetic(String op, Object l, Object r) {
            if (l instanceof String s && r instanceof Long n && op.equals("*")) {
                return s.repeat((int) Math.max(0, n));
            }
            if (l instanceof Long a && r instanceof Long c) {
                return switch (op) {
                    case "+" -> a + c;
                    case "-" -> a - c;
                    case "*" -> a * c;
                    case "/" -> (double) a / c;
                    case "//" -> Math.floorDiv(a, c);
                    case "%" -> Math.floorMod(a, c);
                    case "**" -> c >= 0 ? (Object) (long) Math.pow(a, c) : Math.pow(a, c);
                    default -> throw new TemplateException("unknown operator " + op, 0);
                };
            }
            double a = PyValues.toDouble(l);
            double c = PyValues.toDouble(r);
            return switch (op) {
                case "+" -> a + c;
                case "-" -> a - c;
                case "*" -> a * c;
                case "/" -> a / c;
                case "//" -> Math.floor(a / c);
                case "%" -> a - c * Math.floor(a / c);
                case "**" -> Math.pow(a, c);
                default -> throw new TemplateException("unknown operator " + op, 0);
            };
        }

        private static boolean contains(Object container, Object item) {
            if (container instanceof String s) {
                return item instanceof String sub && s.contains(sub);
            }
            if (container instanceof List<?> list) {
                for (Object o : list) {
                    if (PyValues.equal(o, item)) {
                        return true;
                    }
                }
                return false;
            }
            if (container instanceof Map<?, ?> map) {
                return map.containsKey(item);
            }
            if (container instanceof Namespace ns) {
                return ns.values.containsKey(item);
            }
            return false;
        }

        static Object attribute(Object target, String name) {
            if (target instanceof Map<?, ?> map) {
                return map.containsKey(name) ? map.get(name) : UNDEFINED;
            }
            if (target instanceof Namespace ns) {
                return ns.values.containsKey(name) ? ns.values.get(name) : UNDEFINED;
            }
            // Methods are resolved at the call; a bare attribute of anything else is undefined.
            return UNDEFINED;
        }

        static Object item(Object target, Object key) {
            if (target instanceof Map<?, ?> map) {
                String k = key instanceof String s ? s : str(key);
                return map.containsKey(k) ? map.get(k) : UNDEFINED;
            }
            if (target instanceof Namespace ns) {
                return ns.values.getOrDefault(str(key), UNDEFINED);
            }
            if (key instanceof Long index) {
                if (target instanceof List<?> list) {
                    long i = index < 0 ? list.size() + index : index;
                    return i >= 0 && i < list.size() ? list.get((int) i) : UNDEFINED;
                }
                if (target instanceof String s) {
                    long i = index < 0 ? s.length() + index : index;
                    return i >= 0 && i < s.length() ? String.valueOf(s.charAt((int) i)) : UNDEFINED;
                }
            }
            if (target == UNDEFINED) {
                return UNDEFINED;
            }
            return UNDEFINED;
        }

        static Object slice(Object target, Object start, Object stop, Object step) {
            boolean isString = target instanceof String;
            List<Object> items;
            if (isString) {
                items = new ArrayList<>();
                for (char c : ((String) target).toCharArray()) {
                    items.add(String.valueOf(c));
                }
            } else if (target instanceof List<?> l) {
                items = new ArrayList<>(l);
            } else {
                return UNDEFINED;
            }
            int n = items.size();
            long st = step == null ? 1 : (Long) step;
            if (st == 0) {
                throw new TemplateException("slice step cannot be zero", 0);
            }
            long lo;
            long hi;
            if (st > 0) {
                lo = start == null ? 0 : clamp((Long) start, n, 0, n);
                hi = stop == null ? n : clamp((Long) stop, n, 0, n);
            } else {
                lo = start == null ? n - 1 : clamp((Long) start, n, -1, n - 1);
                hi = stop == null ? -1 : clamp((Long) stop, n, -1, n - 1);
            }
            List<Object> out = new ArrayList<>();
            for (long i = lo; st > 0 ? i < hi : i > hi; i += st) {
                out.add(items.get((int) i));
            }
            if (isString) {
                StringBuilder sb = new StringBuilder();
                out.forEach(o -> sb.append((String) o));
                return sb.toString();
            }
            return out;
        }

        private static long clamp(long index, int n, long min, long max) {
            long i = index < 0 ? index + n : index;
            return Math.max(min, Math.min(max, i));
        }

        static List<Object> iterate(Object v) {
            if (v == null || v == UNDEFINED) {
                return List.of();
            }
            if (v instanceof List<?> l) {
                return new ArrayList<>(l);
            }
            if (v instanceof Map<?, ?> m) {
                return new ArrayList<>(m.keySet());
            }
            if (v instanceof String s) {
                List<Object> out = new ArrayList<>();
                for (char c : s.toCharArray()) {
                    out.add(String.valueOf(c));
                }
                return out;
            }
            throw new TemplateException(repr(v) + " is not iterable", 0);
        }

        // ---- calls ----

        private Object call(Call c, Scope scope) {
            List<Object> args = new ArrayList<>();
            for (Expr a : c.args()) {
                args.add(eval(a, scope));
            }
            Map<String, Object> kwargs = new LinkedHashMap<>();
            for (Map.Entry<String, Expr> k : c.kwargs().entrySet()) {
                kwargs.put(k.getKey(), eval(k.getValue(), scope));
            }
            if (c.callee() instanceof Attr a) {
                Object target = eval(a.target(), scope);
                if (!(target instanceof Map<?, ?> m && m.get(a.name()) instanceof Callable)) {
                    return method(target, a.name(), args, kwargs, c.line());
                }
            }
            if (c.callee() instanceof Name n) {
                Object fn = scope.get(n.name());
                if (fn instanceof Callable callable) {
                    return callable.call(args, kwargs);
                }
                switch (n.name()) {
                    case "raise_exception" ->
                            throw new TemplateException(
                                    "template raised: " + (args.isEmpty() ? "" : str(args.get(0))),
                                    c.line());
                    case "namespace" -> {
                        Namespace ns = new Namespace();
                        if (!args.isEmpty() && args.get(0) instanceof Map<?, ?> init) {
                            init.forEach((k, v) -> ns.values.put(String.valueOf(k), v));
                        }
                        ns.values.putAll(kwargs);
                        return ns;
                    }
                    case "range" -> {
                        long start = args.size() > 1 ? (Long) args.get(0) : 0;
                        long stop = (Long) args.get(args.size() > 1 ? 1 : 0);
                        long step = args.size() > 2 ? (Long) args.get(2) : 1;
                        List<Object> out = new ArrayList<>();
                        for (long i = start; step > 0 ? i < stop : i > stop; i += step) {
                            out.add(i);
                        }
                        return out;
                    }
                    case "dict" -> {
                        return new LinkedHashMap<>(kwargs);
                    }
                    default -> {}
                }
                if (n.name().equals("strftime_now") && fn != UNDEFINED) {
                    return strftime(str(args.get(0)), LocalDateTime.now());
                }
            }
            Object callee = eval(c.callee(), scope);
            if (callee instanceof Callable callable) {
                return callable.call(args, kwargs);
            }
            throw new TemplateException(
                    "template line " + c.line() + ": not callable: " + describe(c.callee()),
                    c.line());
        }

        private static String describe(Expr e) {
            return e instanceof Name n ? n.name() : e instanceof Attr a ? a.name() : "expression";
        }

        @SuppressWarnings("unchecked")
        private static Object method(
                Object target,
                String name,
                List<Object> args,
                Map<String, Object> kwargs,
                int line) {
            if (target instanceof String s) {
                switch (name) {
                    case "strip", "lstrip", "rstrip" -> {
                        String chars =
                                args.isEmpty() || args.get(0) == null ? null : str(args.get(0));
                        return strip(s, chars, !name.equals("rstrip"), !name.equals("lstrip"));
                    }
                    case "startswith" -> {
                        return startsOrEnds(s, args.get(0), true);
                    }
                    case "endswith" -> {
                        return startsOrEnds(s, args.get(0), false);
                    }
                    case "split" -> {
                        String sep =
                                args.isEmpty() || args.get(0) == null ? null : str(args.get(0));
                        long max = args.size() > 1 ? (Long) args.get(1) : -1;
                        return split(s, sep, max);
                    }
                    case "rsplit" -> {
                        String sep =
                                args.isEmpty() || args.get(0) == null ? null : str(args.get(0));
                        long max = args.size() > 1 ? (Long) args.get(1) : -1;
                        return rsplit(s, sep, max);
                    }
                    case "upper" -> {
                        return s.toUpperCase(Locale.ROOT);
                    }
                    case "lower" -> {
                        return s.toLowerCase(Locale.ROOT);
                    }
                    case "title" -> {
                        return title(s);
                    }
                    case "capitalize" -> {
                        return s.isEmpty()
                                ? s
                                : Character.toUpperCase(s.charAt(0))
                                        + s.substring(1).toLowerCase(Locale.ROOT);
                    }
                    case "replace" -> {
                        return s.replace(str(args.get(0)), str(args.get(1)));
                    }
                    case "find" -> {
                        return (long) s.indexOf(str(args.get(0)));
                    }
                    case "count" -> {
                        String sub = str(args.get(0));
                        long count = 0;
                        for (int i = s.indexOf(sub);
                                i >= 0 && !sub.isEmpty();
                                i = s.indexOf(sub, i + sub.length())) {
                            count++;
                        }
                        return count;
                    }
                    case "join" -> {
                        List<String> parts = new ArrayList<>();
                        for (Object o : iterate(args.get(0))) {
                            parts.add(str(o));
                        }
                        return String.join(s, parts);
                    }
                    case "isdigit" -> {
                        return !s.isEmpty() && s.chars().allMatch(Character::isDigit);
                    }
                    default -> {}
                }
            }
            if (target instanceof Map<?, ?> map) {
                Map<String, Object> m = (Map<String, Object>) map;
                switch (name) {
                    case "get" -> {
                        Object key = args.get(0);
                        Object fallback = args.size() > 1 ? args.get(1) : null;
                        return m.containsKey(str(key)) ? m.get(str(key)) : fallback;
                    }
                    case "items" -> {
                        List<Object> out = new ArrayList<>();
                        m.forEach((k, v) -> out.add(List.of(k, v == null ? NONE_MARKER : v)));
                        return unmark(out);
                    }
                    case "keys" -> {
                        return new ArrayList<Object>(m.keySet());
                    }
                    case "values" -> {
                        return new ArrayList<>(m.values());
                    }
                    default -> {}
                }
            }
            if (target instanceof List<?> list) {
                if (name.equals("index")) {
                    for (int i = 0; i < list.size(); i++) {
                        if (PyValues.equal(list.get(i), args.get(0))) {
                            return (long) i;
                        }
                    }
                    throw new TemplateException("value not in list", line);
                }
                if (name.equals("count")) {
                    return list.stream().filter(o -> PyValues.equal(o, args.get(0))).count();
                }
            }
            throw new TemplateException(
                    "template line "
                            + line
                            + ": unsupported method "
                            + name
                            + "() on "
                            + typeName(target),
                    line);
        }

        /** {@code List.of} refuses nulls; None values in pairs go through a marker. */
        private static final Object NONE_MARKER = new Object();

        private static List<Object> unmark(List<Object> pairs) {
            List<Object> out = new ArrayList<>();
            for (Object p : pairs) {
                List<?> pair = (List<?>) p;
                List<Object> fixed = new ArrayList<>();
                for (Object o : pair) {
                    fixed.add(o == NONE_MARKER ? null : o);
                }
                out.add(fixed);
            }
            return out;
        }

        private static String typeName(Object v) {
            if (v == UNDEFINED) {
                return "an undefined value";
            }
            if (v == null) {
                return "None";
            }
            if (v instanceof String) {
                return "a string";
            }
            if (v instanceof List) {
                return "a list";
            }
            if (v instanceof Map) {
                return "a mapping";
            }
            return v.getClass().getSimpleName();
        }

        private static boolean startsOrEnds(String s, Object prefix, boolean start) {
            if (prefix instanceof List<?> options) {
                for (Object o : options) {
                    if (start ? s.startsWith(str(o)) : s.endsWith(str(o))) {
                        return true;
                    }
                }
                return false;
            }
            return start ? s.startsWith(str(prefix)) : s.endsWith(str(prefix));
        }

        static String strip(String s, String chars, boolean left, boolean right) {
            int a = 0;
            int b = s.length();
            while (left
                    && a < b
                    && (chars == null
                            ? Character.isWhitespace(s.charAt(a))
                            : chars.indexOf(s.charAt(a)) >= 0)) {
                a++;
            }
            while (right
                    && b > a
                    && (chars == null
                            ? Character.isWhitespace(s.charAt(b - 1))
                            : chars.indexOf(s.charAt(b - 1)) >= 0)) {
                b--;
            }
            return s.substring(a, b);
        }

        static List<Object> split(String s, String sep, long max) {
            List<Object> out = new ArrayList<>();
            if (sep == null) {
                String rest = strip(s, null, true, false);
                while (!rest.isEmpty()) {
                    if (max >= 0 && out.size() == max) {
                        out.add(strip(rest, null, false, true));
                        return out;
                    }
                    int k = 0;
                    while (k < rest.length() && !Character.isWhitespace(rest.charAt(k))) {
                        k++;
                    }
                    out.add(rest.substring(0, k));
                    rest = strip(rest.substring(k), null, true, false);
                }
                return out;
            }
            if (sep.isEmpty()) {
                throw new TemplateException("empty separator", 0);
            }
            int from = 0;
            while (true) {
                int at = s.indexOf(sep, from);
                if (at < 0 || (max >= 0 && out.size() == max)) {
                    out.add(s.substring(from));
                    return out;
                }
                out.add(s.substring(from, at));
                from = at + sep.length();
            }
        }

        static List<Object> rsplit(String s, String sep, long max) {
            if (max < 0 || sep == null) {
                return split(s, sep, max);
            }
            List<Object> out = new ArrayList<>();
            int end = s.length();
            while (out.size() < max) {
                int at = s.lastIndexOf(sep, end - sep.length());
                if (at < 0 || end - sep.length() < 0) {
                    break;
                }
                out.add(0, s.substring(at + sep.length(), end));
                end = at;
            }
            out.add(0, s.substring(0, end));
            return out;
        }

        private static String title(String s) {
            StringBuilder sb = new StringBuilder();
            boolean start = true;
            for (char c : s.toCharArray()) {
                sb.append(start ? Character.toUpperCase(c) : Character.toLowerCase(c));
                start = !Character.isLetter(c);
            }
            return sb.toString();
        }

        // ---- filters and tests ----

        private Object filter(Filter f, Scope scope) {
            Object v = eval(f.target(), scope);
            List<Object> args = new ArrayList<>();
            for (Expr a : f.args()) {
                args.add(eval(a, scope));
            }
            Map<String, Object> kwargs = new LinkedHashMap<>();
            f.kwargs().forEach((k, e) -> kwargs.put(k, eval(e, scope)));
            switch (f.name()) {
                case "tojson" -> {
                    Object indent =
                            kwargs.getOrDefault("indent", args.isEmpty() ? null : args.get(0));
                    String itemSep = null;
                    String keySep = null;
                    if (kwargs.get("separators") instanceof List<?> seps && seps.size() == 2) {
                        itemSep = str(seps.get(0));
                        keySep = str(seps.get(1));
                    }
                    return PyValues.toJson(
                            v,
                            indent == null ? null : ((Long) indent).intValue(),
                            itemSep,
                            keySep,
                            truthy(kwargs.get("sort_keys")));
                }
                case "trim" -> {
                    return strip(str(v), args.isEmpty() ? null : str(args.get(0)), true, true);
                }
                case "string" -> {
                    return v == UNDEFINED ? "" : str(v);
                }
                case "length", "count" -> {
                    if (v instanceof String s) {
                        return (long) s.length();
                    }
                    if (v instanceof Map<?, ?> m) {
                        return (long) m.size();
                    }
                    return (long) iterate(v).size();
                }
                case "safe", "e", "escape" -> {
                    // Chat templates render without autoescaping: these change nothing.
                    return f.name().equals("safe") ? v : str(v);
                }
                case "items" -> {
                    return v == UNDEFINED || v == null
                            ? List.of()
                            : method(v, "items", List.of(), Map.of(), f.line());
                }
                case "join" -> {
                    String sep = args.isEmpty() ? "" : str(args.get(0));
                    List<String> parts = new ArrayList<>();
                    for (Object o : iterate(v)) {
                        parts.add(str(o));
                    }
                    return String.join(sep, parts);
                }
                case "default", "d" -> {
                    Object fallback = args.isEmpty() ? "" : args.get(0);
                    boolean boolean_ = args.size() > 1 && truthy(args.get(1));
                    return v == UNDEFINED || (boolean_ && !truthy(v)) ? fallback : v;
                }
                case "replace" -> {
                    return str(v).replace(str(args.get(0)), str(args.get(1)));
                }
                case "upper" -> {
                    return str(v).toUpperCase(Locale.ROOT);
                }
                case "lower" -> {
                    return str(v).toLowerCase(Locale.ROOT);
                }
                case "capitalize" -> {
                    String s = str(v);
                    return s.isEmpty()
                            ? s
                            : Character.toUpperCase(s.charAt(0))
                                    + s.substring(1).toLowerCase(Locale.ROOT);
                }
                case "title" -> {
                    return title(str(v));
                }
                case "first" -> {
                    List<Object> items = iterate(v);
                    return items.isEmpty() ? UNDEFINED : items.get(0);
                }
                case "last" -> {
                    List<Object> items = iterate(v);
                    return items.isEmpty() ? UNDEFINED : items.get(items.size() - 1);
                }
                case "list" -> {
                    return iterate(v);
                }
                case "reverse" -> {
                    if (v instanceof String s) {
                        return new StringBuilder(s).reverse().toString();
                    }
                    List<Object> items = iterate(v);
                    java.util.Collections.reverse(items);
                    return items;
                }
                case "int" -> {
                    if (v instanceof String s) {
                        try {
                            return Long.parseLong(s.strip());
                        } catch (NumberFormatException e) {
                            return 0L;
                        }
                    }
                    return (long) PyValues.toDouble(v);
                }
                case "float" -> {
                    return v instanceof String s
                            ? Double.parseDouble(s.strip())
                            : PyValues.toDouble(v);
                }
                case "abs" -> {
                    return v instanceof Long l ? Math.abs(l) : Math.abs(PyValues.toDouble(v));
                }
                case "indent" -> {
                    long width = args.isEmpty() ? 4 : (Long) args.get(0);
                    String pad = " ".repeat((int) width);
                    return str(v).replace("\n", "\n" + pad);
                }
                case "map" -> {
                    if (kwargs.containsKey("attribute")) {
                        String attr = str(kwargs.get("attribute"));
                        List<Object> out = new ArrayList<>();
                        for (Object o : iterate(v)) {
                            out.add(attribute(o, attr));
                        }
                        return out;
                    }
                    String filterName = str(args.get(0));
                    List<Object> out = new ArrayList<>();
                    for (Object o : iterate(v)) {
                        out.add(
                                filter(
                                        new Filter(
                                                new Literal(o),
                                                filterName,
                                                List.of(),
                                                Map.of(),
                                                f.line()),
                                        scope));
                    }
                    return out;
                }
                case "selectattr", "rejectattr" -> {
                    String attr = str(args.get(0));
                    List<Object> out = new ArrayList<>();
                    for (Object o : iterate(v)) {
                        Object a = attribute(o, attr);
                        boolean keep;
                        if (args.size() > 1) {
                            List<Expr> testArgs = new ArrayList<>();
                            for (int i = 2; i < args.size(); i++) {
                                testArgs.add(new Literal(args.get(i)));
                            }
                            keep =
                                    test(
                                            new TestExpr(
                                                    new Literal(a),
                                                    str(args.get(1)),
                                                    false,
                                                    testArgs,
                                                    f.line()),
                                            a,
                                            scope);
                        } else {
                            keep = truthy(a);
                        }
                        if (keep == f.name().equals("selectattr")) {
                            out.add(o);
                        }
                    }
                    return out;
                }
                default ->
                        throw new TemplateException(
                                "template line "
                                        + f.line()
                                        + ": unsupported filter '"
                                        + f.name()
                                        + "'",
                                f.line());
            }
        }

        private boolean test(TestExpr t, Object v, Scope scope) {
            List<Object> args = new ArrayList<>();
            for (Expr a : t.args()) {
                args.add(eval(a, scope));
            }
            return switch (t.name()) {
                case "defined" -> v != UNDEFINED;
                case "undefined" -> v == UNDEFINED;
                case "none" -> v == null;
                case "string" -> v instanceof String;
                case "number" -> PyValues.isNumber(v);
                case "integer" -> v instanceof Long;
                case "float" -> v instanceof Double;
                case "boolean" -> v instanceof Boolean;
                case "true" -> Boolean.TRUE.equals(v);
                case "false" -> Boolean.FALSE.equals(v);
                case "mapping" -> v instanceof Map || v instanceof Namespace;
                case "sequence" -> v instanceof List || v instanceof String;
                case "iterable" -> v instanceof List || v instanceof String || v instanceof Map;
                case "callable" -> v instanceof Callable;
                case "eq", "equalto", "==" -> PyValues.equal(v, args.get(0));
                case "ne", "!=" -> !PyValues.equal(v, args.get(0));
                case "in" -> contains(args.get(0), v);
                case "sameas" ->
                        v == args.get(0)
                                || (v != null && v.equals(args.get(0)) && v instanceof Boolean);
                case "odd" -> v instanceof Long l && l % 2 != 0;
                case "even" -> v instanceof Long l && l % 2 == 0;
                case "divisibleby" -> v instanceof Long l && l % (Long) args.get(0) == 0;
                case "lower" -> v instanceof String s && s.equals(s.toLowerCase(Locale.ROOT));
                case "upper" -> v instanceof String s && s.equals(s.toUpperCase(Locale.ROOT));
                default ->
                        throw new TemplateException(
                                "template line "
                                        + t.line()
                                        + ": unsupported test '"
                                        + t.name()
                                        + "'",
                                t.line());
            };
        }
    }

    /** Python's {@code strftime} for the directives chat templates use. */
    static String strftime(String format, LocalDateTime now) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < format.length(); i++) {
            char c = format.charAt(i);
            if (c != '%' || i + 1 >= format.length()) {
                sb.append(c);
                continue;
            }
            char d = format.charAt(++i);
            switch (d) {
                case 'd' -> sb.append(String.format("%02d", now.getDayOfMonth()));
                case 'm' -> sb.append(String.format("%02d", now.getMonthValue()));
                case 'Y' -> sb.append(now.getYear());
                case 'y' -> sb.append(String.format("%02d", now.getYear() % 100));
                case 'H' -> sb.append(String.format("%02d", now.getHour()));
                case 'M' -> sb.append(String.format("%02d", now.getMinute()));
                case 'S' -> sb.append(String.format("%02d", now.getSecond()));
                case 'b' ->
                        sb.append(
                                now.getMonth()
                                        .getDisplayName(
                                                java.time.format.TextStyle.SHORT, Locale.ENGLISH));
                case 'B' ->
                        sb.append(
                                now.getMonth()
                                        .getDisplayName(
                                                java.time.format.TextStyle.FULL, Locale.ENGLISH));
                case 'a' ->
                        sb.append(
                                now.getDayOfWeek()
                                        .getDisplayName(
                                                java.time.format.TextStyle.SHORT, Locale.ENGLISH));
                case 'A' ->
                        sb.append(
                                now.getDayOfWeek()
                                        .getDisplayName(
                                                java.time.format.TextStyle.FULL, Locale.ENGLISH));
                case 'j' -> sb.append(String.format("%03d", now.getDayOfYear()));
                case '%' -> sb.append('%');
                default -> throw new TemplateException("unsupported strftime directive %" + d, 0);
            }
        }
        return sb.toString();
    }
}
