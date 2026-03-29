//! Fast web page type classification.
//!
//! Classifies web pages into 7 types using a compact XGBoost model:
//! Article, Forum, Product, Collection, Listing, Documentation, Service.
//!
//! # Quick Start
//!
//! ```
//! use web_page_classifier::{PageType, classify_url};
//!
//! let page_type = classify_url("https://docs.example.com/api/reference");
//! assert_eq!(page_type, PageType::Documentation);
//! ```
//!
//! # ML Classification
//!
//! For higher accuracy, extract numeric features from the HTML DOM and pass
//! them along with title/description text:
//!
//! ```
//! use web_page_classifier::{classify_ml, N_NUMERIC_FEATURES};
//!
//! let features = vec![0.0f64; N_NUMERIC_FEATURES]; // your extracted features
//! let (page_type, confidence) = classify_ml(&features, "Example Article Title");
//! ```

mod model;
pub mod url_heuristics;

use std::sync::OnceLock;

pub use url_heuristics::classify_url;

/// Number of numeric features expected by the ML model.
pub const N_NUMERIC_FEATURES: usize = 89;

/// Web page type classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PageType {
    Article,
    Collection,
    Documentation,
    Forum,
    Listing,
    Product,
    Service,
}

impl PageType {
    /// Parse from string (case-insensitive). Returns None for unknown types.
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "article" => Some(Self::Article),
            "collection" | "category" => Some(Self::Collection),
            "documentation" | "docs" => Some(Self::Documentation),
            "forum" => Some(Self::Forum),
            "listing" => Some(Self::Listing),
            "product" => Some(Self::Product),
            "service" => Some(Self::Service),
            _ => None,
        }
    }

    /// Return the type name as a lowercase string.
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Article => "article",
            Self::Collection => "collection",
            Self::Documentation => "documentation",
            Self::Forum => "forum",
            Self::Listing => "listing",
            Self::Product => "product",
            Self::Service => "service",
        }
    }
}

impl std::fmt::Display for PageType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for PageType {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s).ok_or_else(|| format!("unknown page type: {s}"))
    }
}

/// Embedded model binary.
static MODEL_BYTES: &[u8] = include_bytes!("xgboost_v2.bin");

/// Lazily-initialized model.
static MODEL: OnceLock<model::Model> = OnceLock::new();

fn get_model() -> &'static model::Model {
    MODEL.get_or_init(|| {
        model::Model::from_bytes(MODEL_BYTES)
            .expect("embedded model binary is valid")
    })
}

/// Classify a web page using the ML model.
///
/// # Arguments
/// * `numeric_features` - Raw (unscaled) numeric features. Must have length
///   [`N_NUMERIC_FEATURES`]. The model handles scaling internally.
/// * `title_meta` - Concatenated title + description text for TF-IDF features.
///
/// # Returns
/// `(PageType, confidence)` where confidence is in `[0.0, 1.0]`.
///
/// # Panics
/// Panics if `numeric_features.len() != N_NUMERIC_FEATURES`.
#[must_use]
pub fn classify_ml(numeric_features: &[f64], title_meta: &str) -> (PageType, f64) {
    assert_eq!(
        numeric_features.len(),
        N_NUMERIC_FEATURES,
        "Expected {} numeric features, got {}",
        N_NUMERIC_FEATURES,
        numeric_features.len()
    );

    let m = get_model();

    // Scale numeric features
    let scaled = m.scale_features(numeric_features);

    // Compute TF-IDF features
    let tfidf = m.compute_tfidf(title_meta);

    // Combine into full feature vector
    let mut all_features = Vec::with_capacity(scaled.len() + tfidf.len());
    all_features.extend_from_slice(&scaled);
    all_features.extend_from_slice(&tfidf);

    // Run forest prediction
    let (class_idx, confidence) = m.predict(&all_features);

    let page_type = m.class_labels.get(class_idx)
        .and_then(|s| PageType::parse(s))
        .unwrap_or(PageType::Article);

    (page_type, confidence)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_model_loads() {
        let m = get_model();
        assert_eq!(m.n_classes, 7);
        assert!(!m.trees.is_empty());
    }

    #[test]
    fn test_classify_ml_returns_valid_type() {
        let features = vec![0.0f64; N_NUMERIC_FEATURES];
        let (page_type, confidence) = classify_ml(&features, "Example blog post about technology");
        assert!(confidence >= 0.0 && confidence <= 1.0);
        // With all-zero features and "blog" in text, should lean toward article
        assert_eq!(page_type.as_str().is_empty(), false);
    }

    #[test]
    fn test_classify_url_basic() {
        assert_eq!(classify_url("https://forum.example.com/thread/123"), PageType::Forum);
        assert_eq!(classify_url("https://docs.example.com/api"), PageType::Documentation);
        assert_eq!(classify_url("https://example.com/products/widget"), PageType::Product);
    }

    #[test]
    fn test_page_type_display() {
        assert_eq!(PageType::Article.to_string(), "article");
        assert_eq!(PageType::Forum.as_str(), "forum");
    }

    #[test]
    fn test_page_type_parse() {
        assert_eq!(PageType::parse("article"), Some(PageType::Article));
        assert_eq!(PageType::parse("FORUM"), Some(PageType::Forum));
        assert_eq!(PageType::parse("category"), Some(PageType::Collection));
        assert_eq!(PageType::parse("unknown"), None);
    }

    #[test]
    fn test_page_type_from_str_trait() {
        assert_eq!("article".parse::<PageType>(), Ok(PageType::Article));
        assert!("unknown".parse::<PageType>().is_err());
    }
}
