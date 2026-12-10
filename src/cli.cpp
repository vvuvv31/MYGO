#include "cli.hpp"
#include <charconv>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <cmath>
#if defined(MYGO_ADAPTIVECPP_METAL)
#include <locale>
#include <sstream>
#endif
namespace carbon {
namespace {
std::uint64_t integer(std::string_view value) {
    std::uint64_t n{};
    const auto [end,error]=std::from_chars(value.data(),value.data()+value.size(),n);
    if(error!=std::errc{} || end!=value.data()+value.size())
        throw std::invalid_argument("Invalid unsigned integer: "+std::string(value));
    return n;
}
double real(std::string_view value) {
#if defined(MYGO_ADAPTIVECPP_METAL)
    // macOS libc++ does not export floating-point std::from_chars.
    std::istringstream input{std::string(value)};
    input.imbue(std::locale::classic());
    double n{};
    if (value.starts_with('+') || !(input >> std::noskipws >> n) ||
        !input.eof() || !std::isfinite(n))
        throw std::invalid_argument("Invalid finite number: "+std::string(value));
#else
    double n{};const auto [end,error]=std::from_chars(value.data(),value.data()+value.size(),n);
    if(error!=std::errc{} || end!=value.data()+value.size() || !std::isfinite(n))
        throw std::invalid_argument("Invalid finite number: "+std::string(value));
#endif
    return n;
}
}
CliState parse_cli(int argc,char** argv) {
    CliState state;
    for(int i=1;i<argc;++i) {
        const std::string_view key=argv[i];
        if(key=="--help" || key=="-h"){state.help=true;continue;}
        if(i+1==argc)throw std::invalid_argument("Missing value for "+std::string(key));
        const std::string_view value=argv[++i];
        if(key=="--config")state.config_path=value;
        else if(key=="--batch-count")state.batch_count=integer(value);
        else if(key=="--histories-per-batch")state.histories_per_batch=integer(value);
        else if(key=="--batch-output")state.batch_output=value;
        else if(key=="--histories"){state.histories=integer(value);state.histories_overridden=true;}
        else if(key=="--seed"){state.seed=integer(value);state.seed_overridden=true;}
        else if(key=="--dij-output")state.dij_output=value;
        else if(key=="--histories-per-spot")state.histories_per_spot=integer(value);
        else if(key=="--dij-relative-cutoff")state.dij_relative_cutoff=real(value);
        else if(key=="--dij-discarded-fraction")state.dij_discarded_fraction=real(value);
        else if(key=="--dij-max-gib")state.dij_max_gib=real(value);
        else if(key=="--dij-min-free-gib")state.dij_min_free_gib=real(value);
        else throw std::invalid_argument("Unknown argument: "+std::string(key));
    }
    const bool batches=state.batch_count || state.histories_per_batch || !state.batch_output.empty();
    if(batches && (!state.batch_count || !state.histories_per_batch || state.batch_output.empty() || state.histories_overridden))
        throw std::invalid_argument("Use --batch-count N --histories-per-batch H --batch-output NEW_DIR together; do not combine with --histories");
    if(state.histories_overridden && !state.histories)throw std::invalid_argument("Histories must be positive");
    if(!state.dij_output.empty() && (batches || state.histories_overridden))
        throw std::invalid_argument("Dij uses --histories-per-spot, not --histories or repeated batches");
    if(!state.histories_per_spot || state.dij_relative_cutoff<0 || state.dij_relative_cutoff>=1 ||
       state.dij_discarded_fraction<0 || state.dij_discarded_fraction>=1 ||
       state.dij_max_gib<=0 || state.dij_max_gib>1048576 || state.dij_min_free_gib<0)
        throw std::invalid_argument("Invalid Dij histories, truncation or storage limits");
    return state;
}
void print_usage(){std::cout<<"mygo --config examples/<preset>.yaml [--seed N] [--histories N]\n"
    <<"mygo --config examples/<preset>.yaml --batch-count N --histories-per-batch H --batch-output NEW_DIR\n"
    <<"mygo --config field.yaml --dij-output NEW_DIR [--histories-per-spot 1000000] [--dij-relative-cutoff 1e-6] [--dij-discarded-fraction 1e-5] [--dij-max-gib 100] [--dij-min-free-gib 20]\n";}
}
