# v69.cpp -> dag.cpp (v70): explicit-register lockstep S2V4 kernel for 12-thread throughput workers
s=open('v69.cpp',encoding='utf-8').read()
def rep(a,b,cnt=1):
    global s
    assert s.count(a)==cnt, (s.count(a), a[:90])
    s=s.replace(a,b)
rep('// (s, v) with a lockstep kernel; returns false if there is none\n', open('probe/sk6/x24.inc',encoding='utf-8').read()+'// (s, v) with a lockstep kernel; returns false if there is none\n')
rep('    case 12: run_lsy<1, 4>(SL, VL, steps); return true;\n', '    case 12: run_lsy<1, 4>(SL, VL, steps); return true;\n    case 20: if (!g_x24) return false; run_x24(SL, VL, steps); return true;\n')
rep('static bool g_ly = true, g_ly12 = true;', 'static bool g_ly = true, g_ly12 = true, g_x24 = true;')
rep('''    g_ly12 = std::getenv("DAG_NOLY12") == nullptr;\n''','''    g_ly12 = std::getenv("DAG_NOLY12") == nullptr;
    g_x24 = std::getenv("DAG_NOX24") == nullptr;\n''')
open('dag.cpp','w',encoding='utf-8',newline='\n').write(s)
print('ok')
