    ihpr_time::reset();
    if(argc==2 && !strcmp(argv[1],"--version")){puts(IHPR_LABEL);return 0;}
    std::string mode=argc>1?argv[1]:"";
    if((argc!=6&&argc!=7)||(mode!="hpr"&&mode!="hpr-pure"&&mode!="matrix-free")){
        fprintf(stderr,"usage: solve_cone hpr|hpr-pure|matrix-free model.cbf tolerance seconds iterations [point]\n");
        return 2;
    }
    double steps=positive(argv[5]);need(steps<=INT_MAX&&int(steps)==steps,"bad iteration limit");
    Options opts{positive(argv[3]),positive(argv[4]),int(steps),std::getenv("CONIC_TRACE")!=nullptr};
    ihpr_console::Console console(argv[2],opts.tol,opts.seconds,argc==7?argv[6]:nullptr);
    console.family="SOCP";console.algorithm=mode=="hpr"?"HPR + Newton correction":argv[1];
    return solve_conic(mode, argv[2], argc == 7 ? argv[6] : nullptr, opts, console, nullptr);
