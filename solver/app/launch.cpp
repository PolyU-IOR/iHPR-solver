// Only the parent can report the complete process lifetime.
#include "../src/reporting/ihpr_console.hpp"
#include <cerrno>
#include <sys/wait.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
int main(int argc, char **argv) {
    if (argc < 2) return 2;
    ihpr_console::Options options{};
    try{options=ihpr_console::Options::env();}
    catch(const std::exception &e){std::fprintf(stderr,"Invalid %s\n",e.what());return 2;}
    char ns[32];
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    auto now = start.time_since_epoch();
    std::snprintf(ns,sizeof(ns),"%lld",(long long)std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
    if (setenv("IHPR_LAUNCH_NS",ns,1)) return 2;
    pid_t pid=fork();
    if(pid<0)return 2;
    if(!pid) {
        execv(argv[1],argv+1);
        std::perror("start solver");
        _exit(2);
    }
    int status;
    while(waitpid(pid,&status,0)<0)if(errno!=EINTR)return 2;
    double wall=std::chrono::duration<double>(Clock::now()-start).count();
    int code=WIFEXITED(status)?WEXITSTATUS(status):128+WTERMSIG(status);
    std::printf("IHPR_PROCESS {\"launch_ns\":%s,\"wall_time\":%.17g,\"exit\":%d}\n",ns,wall,code);
    if(options.level==3){
        if(options.width<38)std::fprintf(stderr,"Wall  %.4f s\n(reference only)\n",wall);
        else std::fprintf(stderr,"    Wall  %.4f s  (reference only)\n",wall);
    }
    return code;
}
