// Postscript for analyzeHeadless on the analysed MK10 project: print data
// types (structures with field offsets, enums with values) and references to
// functions.
//   analyzeHeadless DIR MK10 -process MK10.exe -noanalysis
//       -postScript DumpTypes.java QUERY_FILE OUT_FILE
// Query lines: a type name ("PRACTICE_INFO"), or "xrefs <function name>"
// (full name as the PDB gives it). Lines starting with # are skipped.
//@category MKX
import java.io.PrintWriter;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

import ghidra.app.script.GhidraScript;
import ghidra.program.model.data.Array;
import ghidra.program.model.data.DataType;
import ghidra.program.model.data.DataTypeComponent;
import ghidra.program.model.data.DataTypeManager;
import ghidra.program.model.data.Structure;
import ghidra.program.model.data.TypeDef;
import ghidra.program.model.data.Union;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.FunctionIterator;
import ghidra.program.model.symbol.Reference;
import ghidra.program.model.symbol.Symbol;

public class DumpTypes extends GhidraScript {
    private final Set<String> done = new HashSet<>();

    private void dumpType(PrintWriter w, DataType dt, int depth) {
        if (!done.add(dt.getPathName())) {
            return;
        }
        List<DataType> nested = new ArrayList<>();
        w.println("== " + dt.getPathName() + "  size 0x" + Integer.toHexString(dt.getLength()));
        if (dt instanceof TypeDef) {
            w.println("  typedef of " + ((TypeDef) dt).getBaseDataType().getPathName());
        }
        if (dt instanceof Structure || dt instanceof Union) {
            DataTypeComponent[] cs = dt instanceof Structure
                ? ((Structure) dt).getDefinedComponents() : ((Union) dt).getComponents();
            for (DataTypeComponent c : cs) {
                w.printf("  +0x%04x %-40s %s (0x%x)%n", c.getOffset(), c.getFieldName(),
                    c.getDataType().getName(), c.getLength());
                DataType t = c.getDataType();
                while (t instanceof Array) {
                    t = ((Array) t).getDataType();
                }
                if (t instanceof TypeDef) {
                    t = ((TypeDef) t).getBaseDataType();
                }
                if (t instanceof Structure || t instanceof ghidra.program.model.data.Enum) {
                    nested.add(t);
                }
            }
        }
        if (dt instanceof ghidra.program.model.data.Enum) {
            ghidra.program.model.data.Enum e = (ghidra.program.model.data.Enum) dt;
            for (String n : e.getNames()) {
                w.printf("  %s = %d%n", n, e.getValue(n));
            }
        }
        if (depth > 0) {
            for (DataType t : nested) {
                dumpType(w, t, depth - 1);
            }
        }
    }

    @Override
    protected void run() throws Exception {
        String[] a = getScriptArgs();
        List<String> lines = Files.readAllLines(Paths.get(a[0]));
        DataTypeManager dtm = currentProgram.getDataTypeManager();
        List<Function> funcs = new ArrayList<>();
        FunctionIterator it = currentProgram.getFunctionManager().getFunctions(true);
        while (it.hasNext()) {
            funcs.add(it.next());
        }
        try (PrintWriter w = new PrintWriter(a[1])) {
            for (String line : lines) {
                line = line.trim();
                if (line.isEmpty() || line.startsWith("#")) {
                    continue;
                }
                if (line.startsWith("xrefs ")) {
                    String name = line.substring(6).trim();
                    w.println("== references to " + name);
                    for (Function f : funcs) {
                        if (!f.getName(true).equals(name)) {
                            continue;
                        }
                        for (Reference r : getReferencesTo(f.getEntryPoint())) {
                            Function from = getFunctionContaining(r.getFromAddress());
                            Symbol s = getSymbolAt(r.getFromAddress());
                            w.printf("  %s %s in %s%s%n", r.getFromAddress(), r.getReferenceType(),
                                from == null ? "(no function)" : from.getName(true),
                                s == null ? "" : " [" + s.getName(true) + "]");
                        }
                    }
                    continue;
                }
                List<DataType> found = new ArrayList<>();
                dtm.findDataTypes(line, found);
                if (found.isEmpty()) {
                    w.println("== " + line + ": not found");
                }
                for (DataType dt : found) {
                    dumpType(w, dt, 2);
                }
            }
        }
        println("DumpTypes: wrote " + a[1]);
    }
}
