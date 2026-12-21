// Opens hotset for a llama-common tool (hotset-speculate, hotset-server)
// and sets the common_params that running on its slots needs.
#pragma once

#include "common.h"
#include "hotset.h"

#include <string>
#include <vector>

// Checks and opens `pack` and `plan` (with the profile `hw`, or none when
// empty) for `params.model`, then sets `params` so the model loads for
// the eval callback: no warmup, no repacked or offloaded expert weights,
// --fit applied ahead with the experts kept in host memory. The caller
// sets `params.cb_eval`. Returns null with the reason printed.
hotset * hotset_params_open(common_params & params, const std::string & pack, const std::string & plan,
                            const std::string & hw);

// Takes --pack, --plan, --hw (and --tokens-out when `tokens_out` is set)
// out of argv into the strings and every other argument into `rest`,
// argv[0] first. Returns false with the reason printed.
bool hotset_params_take(int argc, char ** argv, std::string & pack, std::string & plan, std::string & hw,
                        std::string * tokens_out, std::vector<char *> & rest);
