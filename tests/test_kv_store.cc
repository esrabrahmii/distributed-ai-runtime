#include <gtest/gtest.h>
#include <filesystem>
#include "airt/kv_store.h"
#include "airt/tensor.h"

using airt::KvStore;
using airt::Tensor;
namespace fs = std::filesystem;

class KvStoreTest : public ::testing::Test {
protected:
    fs::path root;
    void SetUp() override {
        root = fs::temp_directory_path() /
               ("airt_kv_test_" + std::to_string(::testing::UnitTest::GetInstance()->random_seed()));
        fs::remove_all(root);
    }
    void TearDown() override { fs::remove_all(root); }
};

TEST_F(KvStoreTest, PutAndGetRoundTrip) {
    KvStore kv(root);
    Tensor<float> t({2, 2}, {1, 2, 3, 4});
    kv.put("weights/W1", t);
    auto loaded = kv.get("weights/W1");
    EXPECT_TRUE(t.equals(loaded));
}

TEST_F(KvStoreTest, ContainsAndRemove) {
    KvStore kv(root);
    EXPECT_FALSE(kv.contains("foo"));
    kv.put("foo", Tensor<float>::ones({3, 3}));
    EXPECT_TRUE(kv.contains("foo"));
    kv.remove("foo");
    EXPECT_FALSE(kv.contains("foo"));
}

TEST_F(KvStoreTest, KeysListsAllEntries) {
    KvStore kv(root);
    kv.put("alpha", Tensor<float>::ones({2}));
    kv.put("beta",  Tensor<float>::ones({3}));
    kv.put("model/layer1/W", Tensor<float>::ones({4}));
    auto keys = kv.keys();
    ASSERT_EQ(keys.size(), 3u);
    // sorted alphabetically
    EXPECT_EQ(keys[0], "alpha");
    EXPECT_EQ(keys[1], "beta");
    EXPECT_EQ(keys[2], "model/layer1/W");
}

TEST_F(KvStoreTest, MissingKeyThrows) {
    KvStore kv(root);
    EXPECT_THROW({ (void)kv.get("missing"); }, std::out_of_range);
}

TEST_F(KvStoreTest, InvalidKeyCharactersThrow) {
    KvStore kv(root);
    Tensor<float> t = Tensor<float>::ones({1});
    EXPECT_THROW(kv.put("has space", t), std::invalid_argument);
    EXPECT_THROW(kv.put("has*star", t), std::invalid_argument);
    EXPECT_THROW(kv.put("", t), std::invalid_argument);
}

TEST_F(KvStoreTest, OverwriteExistingKey) {
    KvStore kv(root);
    kv.put("x", Tensor<float>::full({2}, 1.0f));
    kv.put("x", Tensor<float>::full({2}, 9.0f));
    auto out = kv.get("x");
    EXPECT_FLOAT_EQ(out.data()[0], 9.0f);
}

#if AIRT_HAVE_MMAP
TEST_F(KvStoreTest, GetMappedReturnsSameData) {
    KvStore kv(root);
    auto t = Tensor<float>::random({16, 32}, -1.0f, 1.0f, 7);
    kv.put("weights", t);
    auto mt = kv.get_mapped("weights");
    EXPECT_EQ(mt.shape(), t.shape());
    auto materialized = mt.to_tensor();
    EXPECT_TRUE(t.equals(materialized, 1e-7f));
}

TEST_F(KvStoreTest, GetMappedThrowsOnMissingKey) {
    KvStore kv(root);
    EXPECT_THROW({ (void)kv.get_mapped("ghost"); }, std::out_of_range);
}
#endif
