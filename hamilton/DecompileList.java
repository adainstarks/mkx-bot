// Postscript for analyzeHeadless: decompile the functions named in a list file
// into one .c file each.
//   analyzeHeadless ... -postScript DecompileList.java LIST_FILE OUT_DIR
// List lines: a full name as the PDB gives it ("FG_GAME_INFO::SetGameMode"),
// a prefix ending in * ("RollbackSerializer::*"), or an address (0x14048ef10).
// Lines starting with # are skipped.
//@category MKX
import java.io.File;
import java.io.PrintWriter;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import ghidra.app.decompiler.DecompInterface;
import ghidra.app.decompiler.DecompileOptions;
import ghidra.app.decompiler.DecompileResults;
import ghidra.app.script.GhidraScript;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.FunctionIterator;

public class DecompileList extends GhidraScript {
    @Override
    protected void run() throws Exception {
        String[] a = getScriptArgs();
        File list = new File(a[0]);
        File outDir = new File(a[1]);
        outDir.mkdirs();

        Map<String, Function> byName = new HashMap<>();
        List<Function> all = new ArrayList<>();
        FunctionIterator it = currentProgram.getFunctionManager().getFunctions(true);
        while (it.hasNext()) {
            Function f = it.next();
            all.add(f);
            byName.putIfAbsent(f.getName(true), f);
        }
        println("DecompileList: " + all.size() + " functions in the program");

        Set<Function> want = new LinkedHashSet<>();
        for (String line : Files.readAllLines(list.toPath())) {
            line = line.trim();
            if (line.isEmpty() || line.startsWith("#")) {
                continue;
            }
            int before = want.size();
            if (line.startsWith("0x")) {
                Function f = getFunctionAt(toAddr(line));
                if (f != null) {
                    want.add(f);
                }
            }
            else if (line.endsWith("*")) {
                String p = line.substring(0, line.length() - 1);
                for (Function f : all) {
                    if (f.getName(true).startsWith(p)) {
                        want.add(f);
                    }
                }
            }
            else if (byName.containsKey(line)) {
                want.add(byName.get(line));
            }
            if (want.size() == before) {
                println("DecompileList: no function for '" + line + "'");
            }
        }

        DecompInterface d = new DecompInterface();
        d.setOptions(new DecompileOptions());
        d.openProgram(currentProgram);
        int n = 0;
        for (Function f : want) {
            if (monitor.isCancelled()) {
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
        d.dispose();
        println("DecompileList: wrote " + n + " files to " + outDir);
    }
}
