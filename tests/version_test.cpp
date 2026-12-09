#include "kestrel/version.hpp"

#include <gtest/gtest.h>

TEST(Version, ReturnsCurrentVersion) { EXPECT_EQ(kestrel::version(), "0.1.0"); }
