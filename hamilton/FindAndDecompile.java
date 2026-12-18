// Postscript for analyzeHeadless: find every function whose name or signature
// contains one of the query substrings (case ignored), and every other named
// symbol whose name does, list them (with who references the symbols) in
// OUT_DIR/_index.txt, and decompile the functions into one .c file each.
//   analyzeHeadless ... -postScript FindAndDecompile.java QUERY_FILE OUT_DIR
// Query lines: substrings; "max N" caps how many functions are decompiled.
// Lines starting with # are skipped. (12-04: where the AI's AIAttackProps live)
//@category MKX
import ghidra.app.decompiler.DecompInterface;
import ghidra.app.decompiler.DecompileOptions;
import ghidra.app.decompiler.DecompileResults;
import ghidra.app.script.GhidraScript;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.FunctionIterator;
import ghidra.program.model.symbol.Reference;
import ghidra.program.model.symbol.Symbol;
import ghidra.program.model.symbol.SymbolIterator;
import ghidra.program.model.symbol.SymbolType;

import java.io.File;
import java.io.PrintWriter;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;

public class FindAndDecompile extends GhidraScript {
    @Override
    protected void run() throws Exception {
        String[] a = getScriptArgs();
        File outDir = new File(a[1]);
        outDir.mkdirs();
        List<String> subs = new ArrayList<>();
        int max = 300;
        for (String line : Files.readAllLines(new File(a[0]).toPath())) {
            line = line.trim();
            if (line.isEmpty() || line.startsWith("#")) {
                continue;
            }
            if (line.startsWith("max ")) {
                max = Integer.parseInt(line.substring(4).trim());
                continue;
            }
            subs.add(line.toLowerCase());
        }
        Set<Function> want = new LinkedHashSet<>();
        try (PrintWriter idx = new PrintWriter(new File(outDir, "_index.txt"))) {
            FunctionIterator it = currentProgram.getFunctionManager().getFunctions(true);
            while (it.hasNext()) {
                Function f = it.next();
                String name = f.getName(true);
                String sig = f.getPrototypeString(false, false);
                String hay = (name + " " + sig).toLowerCase();
                for (String s : subs) {
                    if (hay.contains(s)) {
                        idx.println("F " + f.getEntryPoint() + "  " + name + "  |  " + sig);
                        want.add(f);
                        break;
                    }
                }
            }
            SymbolIterator si = currentProgram.getSymbolTable().getAllSymbols(false);
            while (si.hasNext()) {
                Symbol s = si.next();
                if (s.getSymbolType() == SymbolType.FUNCTION) {
                    continue;
                }
                String name = s.getName(true).toLowerCase();
                for (String q : subs) {
                    if (name.contains(q)) {
                        StringBuilder refs = new StringBuilder();
                        int n = 0;
                        for (Reference r : s.getReferences()) {
                            Function f = getFunctionContaining(r.getFromAddress());
                            if (f != null && n < 16) {
                                refs.append(f.getName(true)).append("; ");
                                n++;
                            }
                        }
                        idx.println("S " + s.getAddress() + "  " + s.getName(true) + "  " + s.getSymbolType() + "  refs: " + refs);
                        break;
                    }
                }
            }
        }
        DecompInterface d = new DecompInterface();
        d.setOptions(new DecompileOptions());
        d.openProgram(currentProgram);
        int n = 0;
        for (Function f : want) {
            if (monitor.isCancelled() || n >= max) {
                break;
            }
            DecompileResults r = d.decompileFunction(f, 120, monitor);
            String name = f.getName(true).replaceAll("[^A-Za-z0-9_.-]", "_");
            if (name.length() > 150) {
                name = name.substring(0, 150);
            }
            File out = new File(outDir, name + "@" + f.getEntryPoint() + ".c");
            try (PrintWriter w = new PrintWriter(out)) {
                w.println("// " + f.getName(true) + " at " + f.getEntryPoint());
                if (r != null && r.decompileCompleted()) {
                    w.println(r.getDecompiledFunction().getC());
                }
                else {
                    w.println("// decompile failed: " + (r == null ? "null" : r.getErrorMessage()));
                }
            }
            n++;
        }
        println("FindAndDecompile: " + want.size() + " functions matched, " + n + " decompiled");
    }
}
