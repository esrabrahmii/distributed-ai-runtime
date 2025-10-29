#include <gtest/gtest.h>
#include <filesystem>
#include "airt/io.h"
#include "airt/tensor.h"

using airt::Shape;
using airt::Tensor;
namespace fs = std::filesystem;

TEST(IO, RoundTrip2D) {
    Tensor<float> a({3, 4}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    auto p = fs::temp_directory_path() / "airt_test_io_2d.airt";
    airt::io::save_tensor(a, p);
    auto b = airt::io::load_tensor(p);
    EXPECT_EQ(a.shape(), b.shape());
    EXPECT_TRUE(a.equals(b));
    fs::remove(p);
}

TEST(IO, RoundTripLargeRandom) {
    auto a = Tensor<float>::random({64, 128}, -1.0f, 1.0f, 42);
    auto p = fs::temp_directory_path() / "airt_test_io_big.airt";
    airt::io::save_tensor(a, p);
    auto b = airt::io::load_tensor(p);
    EXPECT_TRUE(a.equals(b, 1e-7f));
    fs::remove(p);
}

TEST(IO, RoundTrip1D) {
    Tensor<float> a({5}, {0.1f, 0.2f, 0.3f, 0.4f, 0.5f});
    auto p = fs::temp_directory_path() / "airt_test_io_1d.airt";
    airt::io::save_tensor(a, p);
    auto b = airt::io::load_tensor(p);
    EXPECT_TRUE(a.equals(b));
    fs::remove(p);
}

TEST(IO, FileFormatHasMagic) {
    auto a = Tensor<float>::ones({2, 2});
    auto p = fs::temp_directory_path() / "airt_test_magic.airt";
    airt::io::save_tensor(a, p);
    std::ifstream f(p, std::ios::binary);
    char m[4];
    f.read(m, 4);
    EXPECT_EQ(m[0], 'A');
    EXPECT_EQ(m[1], 'I');
    EXPECT_EQ(m[2], 'R');
    EXPECT_EQ(m[3], 'T');
    fs::remove(p);
}

TEST(IO, BadMagicThrows) {
    auto p = fs::temp_directory_path() / "airt_test_bad.airt";
    {
        std::ofstream f(p, std::ios::binary);
        const char garbage[64] = {"NOTAVALIDHEADER"};
        f.write(garbage, 64);
    }
    EXPECT_THROW({ (void)airt::io::load_tensor(p); }, std::runtime_error);
    fs::remove(p);
}

TEST(IO, MissingFileThrows) {
    auto p = fs::temp_directory_path() / "airt_definitely_does_not_exist_xyz.airt";
    EXPECT_THROW({ (void)airt::io::load_tensor(p); }, std::runtime_error);
}
