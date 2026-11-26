#include "reference.hpp"

#include <iostream>
#include <string>

int main() try {
    const auto oracle = two_pass({1.0, 3.0, 5.0, 7.0});
    if (oracle.count != 4 || oracle.mean != 4 || oracle.m2 != 20)
        throw std::runtime_error("oracle failed analytic control");
    unsigned cases = 0;
    check_cases([&](const char* label, const std::vector<double>& data) {
        std::vector<Moments> level;
        for (double x : data) level.push_back({1, x, 0});
        while (level.size() > 1) {
            std::vector<Moments> next;
            for (std::size_t i = 0; i < level.size(); i += 2)
                next.push_back(combine(level[i], i + 1 < level.size() ? level[i + 1] : Moments{}));
            level.swap(next);
        }
        try {
            verify(level.empty() ? Moments{} : level.front(), two_pass(data));
        } catch (const std::exception& error) {
            throw std::runtime_error(std::string(label) + ": " + error.what());
        }
        ++cases;
    });
    std::cout << "CPU reduction passed " << cases << " cases\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
