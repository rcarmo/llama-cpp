#!/usr/bin/env python3
"""CPU-only regression for the trace observer. Creates and removes owned project scratch."""
import os,pathlib,shutil,struct,subprocess,tempfile
repo=pathlib.Path(__file__).resolve().parents[3];env_sh=repo/'tools/local/env.sh'
root=pathlib.Path(subprocess.check_output(['bash','-c','source "$1"; printf "%s" "$PROJECT_TMP_ROOT"','_',str(env_sh)],text=True))
with tempfile.TemporaryDirectory(prefix='cache-stdio-',dir=root/'tests')as name:
    work=pathlib.Path(name);environment=dict(os.environ,TMPDIR=str(work),TMP=str(work),TEMP=str(work))
    source=work/'probe.c';source.write_text(r'''
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
static FILE * trace;
static void * writer(void * unused) {
    (void)unused;int32_t row[3]={1,2,3};
    for(int i=0;i<1000;i++)if(fwrite(row,4,3,trace)!=3)abort();
    return NULL;
}
int main(int argc,char ** argv) {
    if(argc!=3)return 2;
    trace=fopen(argv[1],"wb");if(!trace)return 3;
    if(fwrite("TEST",1,4,trace)!=4)return 4;
    pthread_t a,b;pthread_create(&a,NULL,writer,NULL);pthread_create(&b,NULL,writer,NULL);
    pthread_join(a,NULL);pthread_join(b,NULL);fclose(trace);
    FILE * other=fopen(argv[2],"wb");int32_t row[3]={4,5,6};fwrite(row,4,3,other);fclose(other);
    return 0;
}
''')
    subprocess.run(['gcc','-O2','-Wall','-Wextra','-shared','-fPIC',str(repo/'tools/local/cache/trace-stdio.c'),'-o',str(work/'trace.so'),'-ldl','-pthread'],env=environment,check=True)
    subprocess.run(['gcc','-O2','-Wall','-Wextra',str(source),'-o',str(work/'probe'),'-pthread'],env=environment,check=True)
    environment.update(LD_PRELOAD=str(work/'trace.so'),LLAMA_MOE_CACHE_TRACE=str(work/'data.bin'),QW_CACHE_EVENTS=str(work/'events.bin'))
    subprocess.run([str(work/'probe'),str(work/'data.bin'),str(work/'other.bin')],env=environment,check=True)
    events=list(struct.iter_unpack('<QQ',(work/'events.bin').read_bytes()))
    assert len(events)==2000 and (work/'data.bin').stat().st_size==24004
    assert [offset for _,offset in events]==list(range(4,24004,12))
    assert all(a[0]<=b[0]for a,b in zip(events,events[1:]))
    assert (work/'other.bin').stat().st_size==12
print('2000 concurrent trace writes: offsets, ordering and closed-FILE reuse passed.')
