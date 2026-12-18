double positive(const char *text){
    char *end=nullptr;
    auto x=std::strtod(text,&end);
    need(end!=text&&*end=='\0'&&std::isfinite(x)&&x>0,"invalid positive parameter");
    return x;
}
void number(const char *name,double x){
    printf(",\"%s\":",name);
    if(std::isfinite(x))printf("%.17g",x);else printf("null");
}
