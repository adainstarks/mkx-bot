// Prescript for analyzeHeadless: hand the PDB analyzer the game's PDB file
// explicitly. Its own search looks at the build machine's path stored in the
// exe, which does not exist here.
//   analyzeHeadless ... -preScript SetPdb.java /path/MK10.pdb
//@category MKX
import java.io.File;

import ghidra.app.plugin.core.analysis.PdbUniversalAnalyzer;
import ghidra.app.script.GhidraScript;

public class SetPdb extends GhidraScript {
    @Override
    protected void run() throws Exception {
        String[] a = getScriptArgs();
        File pdb = new File(a[0]);
        PdbUniversalAnalyzer.setPdbFileOption(currentProgram, pdb);
        println("SetPdb: " + pdb + " exists=" + pdb.exists());
    }
}
